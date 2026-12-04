#!/usr/bin/env python3
"""Replay the scored Qwen4 tuning workloads against one running loopback server."""

import argparse
import ast
import hashlib
import http.client
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

import replay


PROSE = [
    ("route", "Write a short friendly update for a hiking club. Saturday's walk starts at "
     "Pine Lake at 09:15, follows a seven-kilometer loop, and everyone should bring water. "
     "Use three sentences and include all four details."),
    ("dew", "Explain in two or three ordinary sentences why dew appears on grass "
     "overnight. Use the terms water vapor and condensation."),
]
CLAMP_PROMPT = (
    "Write only a two-line Python function named clamp(value, lower, upper). "
    "Assume lower <= upper. Its single return expression must use min and max to "
    "clamp value to this closed interval. No Markdown, docstring or comments."
)


def clamp_is_correct(text):
    """Interpret only the two-argument min/max expression specified in the prompt."""
    code = text.strip()
    fence = chr(96) * 3
    if code.startswith(fence) and code.endswith(fence):
        code = code.split("\n", 1)[1].rsplit(fence, 1)[0]
    body = ast.parse(code).body
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        return False
    fn = body[0]
    names = [arg.arg for arg in fn.args.args]
    if fn.name != "clamp" or names != ["value", "lower", "upper"]:
        return False
    if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return):
        return False

    def value(node, inputs):
        if isinstance(node, ast.Name) and node.id in inputs:
            return inputs[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            ops = {"min": min, "max": max}
            if node.func.id in ops and len(node.args) == 2 and not node.keywords:
                return ops[node.func.id](*(value(arg, inputs) for arg in node.args))
        raise ValueError("unsupported operation in the generated clamp expression")

    samples = [((-7, -2, 4), -2), ((9, -2, 4), 4), ((1.5, -2, 4), 1.5),
               ((-2, -2, 4), -2), ((0, 3, 3), 3)]
    return all(value(fn.body[0].value, dict(zip(names, args))) == expected
               for args, expected in samples)


def stream(args, key, name, prompt, limit):
    payload = {
        "model": args.model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": limit, "temperature": 0, "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream_options": {"include_usage": True}, "timings_per_token": True,
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    pieces, usage, timings = [], {}, {}
    first = finish = None
    done = False
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=480)
    started = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload).encode(), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"{name} returned HTTP {response.status}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line.partition(b":")[2].strip()
            if data == b"[DONE]":
                done = True
                break
            if not data:
                continue
            event = json.loads(data)
            usage.update(event.get("usage") or {})
            timings.update(event.get("timings") or {})
            for choice in event.get("choices", []):
                text = (choice.get("delta") or {}).get("content")
                if text:
                    if first is None:
                        first = time.monotonic() - started
                    pieces.append(text)
                finish = choice.get("finish_reason") or finish
    finally:
        conn.close()
    if not done or first is None:
        raise ValueError(f"{name} had an incomplete response stream")
    text = "".join(pieces)
    proposed = timings.get("draft_n") or 0
    accepted = timings.get("draft_n_accepted") or 0
    if bool(proposed) != bool(args.draft_steps) or not 0 <= accepted <= proposed:
        raise ValueError(f"{name} draft counters do not match the configured steps")
    return text, {
        "kind": name, "prompt": usage["prompt_tokens"], "output": usage["completion_tokens"],
        "cached": timings.get("cache_n", (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
        "first_text_s": round(first, 5), "wall_s": round(time.monotonic() - started, 5),
        "server_decode_tps": timings.get("predicted_per_second"),
        "server_prompt_tps": timings.get("prompt_per_second"),
        "draft_n": proposed, "draft_accepted": accepted,
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "finish_reason": finish,
    }


def run(args, key):
    measured = replay.replay(args.port, args.model, key)
    if not measured[-1]["fact_check"] or any(r["output"] != 160 or not r["decode"]
            or bool(r["draft_n"]) != bool(args.draft_steps) for r in measured):
        raise ValueError("public workload failed its token, timing, draft or fact check")
    cold, warm, prose, code = [], [], [], []
    entries = "\n".join(f"Record {i:04d} is an ordinary placeholder." for i in range(450))
    for marker in ("Juniper", "Quartz"):
        prompt = f"{marker} trial {args.round}.\n" + entries + "\n" + replay.LONG_INSTRUCTION
        text, row = stream(args, key, "cold-" + marker.lower(), prompt, 160)
        row["fact_check"] = "R-217" in text and "85" in text
        if not (row["fact_check"] and row["cached"] <= 64 and 5400 <= row["prompt"] <= 5550
                and row["output"] == 160):
            raise ValueError("cold prompt failed its token, cache or recall check")
        cold.append(row)
    for i in range(3):
        _, row = stream(args, key, f"warm-code-{i+1}", replay.SHORT_PROMPT, 160)
        if row["output"] != 160:
            raise ValueError("warm rolling_mean response ended before 160 output tokens")
        warm.append(row)
    for name, prompt in PROSE:
        for i in range(2):
            text, row = stream(args, key, f"prose-{name}-{i+1}", prompt, 128)
            text = text.lower()
            if name == "route":
                correct = (all(term in text for term in ("pine lake", "water"))
                           and bool(re.search(r"\b0?9:15\b", text))
                           and bool(re.search(r"\b(?:7|seven)[\s-]*(?:km|kilo)", text)))
            else:
                correct = all(term in text for term in ("water vap", "condens", "cool"))
            if not correct:
                raise ValueError(f"{name} failed its factual check")
            prose.append({**row, "correct": correct})
    for i in range(2):
        text, row = stream(args, key, f"functional-clamp-{i+1}", CLAMP_PROMPT, 100)
        if not clamp_is_correct(text):
            raise ValueError("generated clamp failed its five test cases")
        code.append({**row, "correct": True})
    rows = measured + cold + warm + prose + code
    proposed = sum(r["draft_n"] or 0 for r in rows)
    accepted = sum(r["draft_accepted"] or 0 for r in rows)
    if args.draft_steps and (not accepted or proposed % args.draft_steps):
        raise ValueError("draft counts do not represent completed fixed-depth verify iterations")
    result = {
        "config": {"steps": args.draft_steps, "prefill_chunk": args.prefill_chunk, "round": args.round},
        "public_replay": measured, "cold_prefill": cold, "warm_response": warm,
        "ordinary_text": prose, "functional_code": code,
        "metrics": {
            "warm_short_e2e_tps": statistics.median(r["end_to_end_tps"] for r in measured[1:3]),
            "public_short_decode_tps": statistics.median(r["decode"] for r in measured[:3]),
            "warm_first_text_s": statistics.median(r["first_text_s"] for r in warm),
            "cold_first_text_s": statistics.median(r["first_text_s"] for r in cold),
            "cold_wall_s": statistics.median(r["wall_s"] for r in cold),
            "prose_wall_s": statistics.median(r["wall_s"] for r in prose),
            "functional_code_wall_s": statistics.median(r["wall_s"] for r in code),
            "proposed": proposed, "accepted": accepted,
            "accepted_per_verify": accepted * args.draft_steps / proposed if proposed else None,
        },
    }
    if args.long_prefix_check:
        result["long_context"] = long_prefix_check(args, key)
    return result


def long_prefix_check(args, key):
    rng = random.Random(92377)
    rows = ["This is a synthetic fleet inspection ledger. All values are fictitious. Read the ledger and answer the final question."]
    sites = ("Marlin", "Juniper", "Tulip", "Maple", "Topaz", "Quartz", "Violet", "Zinnia")
    parts = ("drive belt", "outer pump", "rear coupling", "transfer valve", "intake gate", "support rail")
    # 1,479 rows produced 51,506 served prompt tokens with the pinned Qwen4 tokenizer.
    for i in range(1479):
        if i == 1479 // 2:
            rows.append("The sole shipment labeled PILOT-COBALT has inspection receipt RVK-739184. All other receipt entries are routine.")
        rows.append(f"Inspection {i+1:05d} at {rng.choice(sites)} outpost: technician checked the "
                    f"{rng.choice(parts)}; routine receipt {rng.randrange(100000,990000)}. Status recorded as stable.")
    prefix = "\n".join(rows)
    cases = [
        ("cold", "What is the inspection receipt for the shipment labeled PILOT-COBALT? Return only the exact receipt."),
        ("cached", "The prior query concerned the same ledger. Re-read the receipt for the unique "
         "PILOT-COBALT shipment and respond only with that identifier."),
    ]
    checks = {}
    for name, query in cases:
        text, row = stream(args, key, "long-" + name, prefix + "\n" + query, 64)
        if not 48000 <= row["prompt"] <= 55000 or "RVK-739184" not in text:
            raise ValueError(f"{name} long-prefix recall failed")
        if (name == "cached" and row["cached"] <= row["prompt"] // 2) or (name == "cold" and row["cached"] > 64):
            raise ValueError(f"{name} long-prefix input did not have the expected cache state")
        checks[name] = {**row, "correct": True}
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Start each geometry separately with the matching server flags. Use the same round "
        "number across candidates and a new round number for a repeat. The first user tokens "
        "differ between cold workloads. Output includes hashes, usage and acceptance."
    ))
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--draft-steps", type=int, required=True, help="server draft depth (0 for MTP off)")
    parser.add_argument("--prefill-chunk", type=int, required=True, help="server prefill length")
    parser.add_argument("--round", type=int, default=1, help="matched trial ID for fresh long inputs")
    parser.add_argument("--output", type=Path, help="result JSON file (default stdout)")
    parser.add_argument("--long-prefix-check", action="store_true",
                        help="include the finalist 51K cold and cached-prefix recall pair")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.draft_steps < 0 or min(args.prefill_chunk, args.round) < 1:
        parser.error("invalid port, draft steps, prefill length or round")
    try:
        key = args.key_file.read_text(encoding="utf-8").strip() if args.key_file else None
        if key is not None and (not key or any(not 33 <= ord(c) <= 126 for c in key)):
            raise ValueError("key file must contain one printable ASCII bearer key")
        result = json.dumps(run(args, key), indent=2) + "\n"
        if args.output:
            args.output.write_text(result, encoding="utf-8")
        else:
            sys.stdout.write(result)
    except (OSError, ValueError, SyntaxError, KeyError, IndexError, http.client.HTTPException) as exc:
        parser.exit(1, f"Tuning replay failed: {exc}\n")


if __name__ == "__main__":
    main()
