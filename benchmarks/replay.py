#!/usr/bin/env python3
"""Replay the published Qwen4 short and long workloads against a local chat server."""

import argparse
import hashlib
import http.client
import json
import sys
import time
from pathlib import Path


SHORT_PROMPT = (
    "Write a Python function named rolling_mean that computes a sliding mean for a list "
    "of numbers. Include input validation, comments, a doctest and a short example. "
    "Output just the code."
)
LONG_INSTRUCTION = (
    "The signed revision for the timing rule is R-217, and the threshold is 85 "
    "milliseconds. Report these two values first, then give Python code for checking "
    "incoming measurements against this threshold."
)
TEMPERATURE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_temperature",
        "description": "Read the temperature of a named city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def replay(port, model, key):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key

    def request(method, path, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            body = json.dumps(payload).encode("utf-8") if payload is not None else None
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"{method} {path} returned HTTP {response.status}")
            return json.load(response)
        finally:
            conn.close()

    def chat(text, limit, **extra):
        body = {
            "model": model, "messages": [{"role": "user", "content": text}],
            "max_tokens": limit, "temperature": 0, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}, **extra,
        }
        start = time.monotonic()
        response = request("POST", "/v1/chat/completions", body)
        return response, time.monotonic() - start

    request("GET", "/v1/models")
    arithmetic, _ = chat("What is 17 times 19? Reply with the number only.", 128)
    text = arithmetic["choices"][0]["message"].get("content") or ""
    if text.strip().rstrip(".") != "323":
        raise ValueError("arithmetic warmup returned a different answer")
    tool_response, _ = chat("Use the read_temperature tool for Oslo.", 192,
                            tools=[TEMPERATURE_TOOL], tool_choice="auto")
    calls = tool_response["choices"][0]["message"].get("tool_calls") or []
    function = calls[0]["function"] if calls else {}
    if function.get("name") != "read_temperature" or "oslo" not in function.get("arguments", "").lower():
        raise ValueError("tool warmup did not return the requested Oslo tool call")

    records = "\n".join(f"Record {i:04d} is an ordinary placeholder." for i in range(450))
    cases = [("short", SHORT_PROMPT)] * 3 + [("long", records + "\n" + LONG_INSTRUCTION)]
    rows = []
    for kind, prompt in cases:
        result, elapsed = chat(prompt, 160)
        timings = result.get("timings") or {}
        usage = result["usage"]
        output = usage["completion_tokens"]
        content = result["choices"][0]["message"].get("content") or ""
        row = {
            "kind": kind,
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "end_to_end_tps": round(output / elapsed, 2),
            "elapsed": round(elapsed, 2),
            "prompt": usage["prompt_tokens"],
            "output": output,
            "decode": timings.get("predicted_per_second"),
            "prefill": timings.get("prompt_per_second"),
            "draft_n": timings.get("draft_n"),
            "draft_accepted": timings.get("draft_n_accepted"),
        }
        if kind == "long":
            row["fact_check"] = "R-217" in content and "85" in content
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "The replay performs model discovery, then two unmeasured arithmetic and tool "
            "checks before three identical short prompts and one 450-record prompt. It "
            "leaves the server's caches in place. Prior service traffic, cache contents "
            "and kernel compilation may differ from the published run. A separate code "
            "validation request overlapped the recorded FreeToken long request. This CLI "
            "submits its own workload sequentially. Server decode "
            "throughput and client end-to-end throughput measure different intervals."
        ),
    )
    parser.add_argument("--port", type=int, default=8080, help="loopback API port (default 8080)")
    parser.add_argument("--model", default="qwen4-35b-a3b", help="served OpenAI model ID")
    parser.add_argument("--key-file", type=Path, help="optional local file containing a bearer key")
    parser.add_argument("--output", type=Path, help="write JSON rows to this file (default stdout)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        key = args.key_file.read_text(encoding="utf-8").strip() if args.key_file else None
        if key is not None and (not key or any(not 33 <= ord(c) <= 126 for c in key)):
            raise ValueError("the key file must contain one printable ASCII bearer key")
        rows = replay(args.port, args.model, key)
        text = json.dumps(rows, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        if not rows[-1]["fact_check"]:
            raise ValueError("long prompt did not return both requested values")
    except (OSError, ValueError, KeyError, IndexError, http.client.HTTPException) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")


if __name__ == "__main__":
    main()
