#!/usr/bin/env python3
"""Measure usable context and two real streaming follow-ups on a chat endpoint.

Send only a deterministic synthetic ledger. The endpoint must support OpenAI
chat completions and Anthropic prompt counting. --count-base-url can select
a tokenizer endpoint for a gateway that does not expose the count API.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def user(text):
    return {"role": "user", "content": text}


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Transport:
    def __init__(self, base, key, timeout):
        parts = urllib.parse.urlsplit(base)
        if parts.scheme not in ("http", "https") or not parts.netloc or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("Expected a base URL without credentials, query, or fragment")
        self.base = base.rstrip("/")
        self.key = key
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)

    def open(self, path, data=None):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
        req = urllib.request.Request(self.base + path, data=body, headers=headers)
        return self.opener.open(req, timeout=self.timeout)

    def json(self, path, data=None):
        with self.open(path, data) as response:
            return json.load(response)


def ledger(rows, marker):
    seed = int(digest(marker)[:16], 16)
    rand = random.Random(seed)
    values = [f"R{tag}-{rand.randrange(100000, 1000000)}" for tag in "ABC"]
    bay = f"Bay-{rand.randrange(100, 1000)}"
    labels = ["First audit", "Middle audit", "Last audit"]
    sites = ["Marlin", "Juniper", "Tulip", "Maple", "Topaz", "Quartz", "Violet", "Zinnia"]
    parts = ["drive belt", "outer pump", "rear coupling", "transfer valve", "intake gate", "support rail"]
    seq = [f"{marker}\nThis synthetic inspection ledger has three special audit entries among routine maintenance records."]
    specials = {0: 0, rows // 2: 1, rows - 1: 2}
    for i in range(rows):
        if i in specials:
            k = specials[i]
            extra = f" Staging location {bay}." if k == 1 else ""
            seq.append(f"{labels[k]}: official receipt {values[k]}.{extra}")
        seq.append(f"Inspection {i+1:06d} at {rand.choice(sites)} outpost: technician checked the {rand.choice(parts)}; routine receipt {rand.randrange(100000, 990000)}. Status recorded as stable.")
    seq.append("What are the official receipts in the First audit, Middle audit and Last audit entries? Give just the three receipts in that order.")
    return "\n".join(seq), values, bay


def wait_for_idle(transport, path, max_wait):
    if not path:
        return
    until = time.monotonic() + max_wait
    consecutive = 0
    while time.monotonic() < until:
        stats = transport.json(path)
        count = stats["requests"]["active"]
        if not isinstance(count, int):
            raise ValueError("Idle endpoint did not return integer requests.active")
        consecutive = consecutive + 1 if count == 0 else 0
        if consecutive == 2:
            return
        time.sleep(.65 if consecutive else 2)
    raise TimeoutError("Candidate did not become idle in the allotted time")


def calibrated_ledger(context, target, marker, count):
    observations = []
    seen = set()
    low = None
    high = None
    rows = max(4, min(192, target // 48))
    for _ in range(20):
        if rows in seen:
            break
        seen.add(rows)
        text, values, bay = ledger(rows, marker)
        try:
            size = count([user(text)])
        except urllib.error.HTTPError as err:
            if err.code not in (400, 413) or low is None or rows <= low[0]:
                raise
            size = context + 1
        observations.append({"rows": rows, "counted_input": size})
        if 0 <= target - size <= 48:
            return text, values, bay, observations
        if size <= target:
            low = (rows, size)
        else:
            high = (rows, size)
        if low and high:
            lo, ls = low
            hi, hs = high
            if hi-lo <= 1:
                break
            rows = max(lo+1, min(hi-1, lo+int((target-ls)*(hi-lo)/max(hs-ls, 1))))
        else:
            fraction = target / max(size,1)
            rows = max(4, int(rows*fraction))
    if low and target-low[1] <= 96:
        return (*ledger(low[0], marker), observations)
    raise ValueError(f"Could not calibrate near {target} tokens. Counts: {observations}")


def stream_turn(transport, model, messages, thinking, max_output, keep_events=False):
    payload = {"model":model, "messages":messages, "stream":True,
               "stream_options":{"include_usage":True}, "temperature":0,
               "max_tokens":max_output, "timings_per_token":True}
    if thinking == "off":
        payload["chat_template_kwargs"] = {"enable_thinking":False}
    elif thinking == "high":
        payload["reasoning_effort"] = "high"
    started = time.perf_counter()
    rec = {"started":utc(),"thinking_request":thinking,"requested_max_output":max_output,
           "request_sha256":digest(json.dumps(messages,ensure_ascii=False,separators=(",",":")))}
    content = []
    reasoning = []
    times, visible_times = [], []
    first_reason = None
    usage = {}
    timings = {}
    finish = None
    done = False
    models = set()
    with transport.open("/v1/chat/completions", payload) as response:
        rec["http_status"] = response.status
        rec["headers_s"] = time.perf_counter()-started
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            stamp = time.perf_counter()-started
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError("Server returned a streaming error")
            times.append(stamp)
            if event.get("usage"):
                usage=event["usage"]
            if event.get("timings"):
                timings.update(event["timings"])
            if event.get("model"):
                models.add(event["model"])
            for choice in event.get("choices",[]):
                delta=choice.get("delta",{})
                thought=delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(thought,str):
                    reasoning.append(thought)
                    if thought.strip() and first_reason is None:
                        first_reason=stamp
                fragment=delta.get("content")
                if isinstance(fragment,str):
                    content.append(fragment)
                    if fragment.strip():
                        visible_times.append(stamp)
                finish=choice.get("finish_reason") or finish
    full="".join(content)
    thought="".join(reasoning)
    elapsed=time.perf_counter()-started
    gaps=[b-a for a,b in zip(visible_times,visible_times[1:])]
    prompt_tokens=usage.get("prompt_tokens")
    cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    cache_source="usage.prompt_tokens_details.cached_tokens" if cached is not None else None
    if cached is None and isinstance(prompt_tokens,int) and isinstance(timings.get("prompt_n"),int):
        cached=prompt_tokens-timings["prompt_n"]
        cache_source="usage.prompt_tokens minus timings.prompt_n"
    rec.update({"finished":utc(),"wall_s":elapsed,"first_sse_s":times[0] if times else None,
                "first_reasoning_s":first_reason,"first_visible_text_s":visible_times[0] if visible_times else None,
                "last_visible_text_s":visible_times[-1] if visible_times else None,"finish_reason":finish,
                "sse_done":done,"sse_events":len(times),"visible_chunks":len(visible_times),
                "visible_max_gap_s":max(gaps,default=None),"visible_median_gap_s":statistics.median(gaps) if gaps else None,
                "response_models":sorted(models),"answer":full,"answer_sha256":digest(full),"visible_words":len(full.split()),
                "reasoning_chars":len(thought),"actual_input_tokens":prompt_tokens,"reported_output_tokens":usage.get("completion_tokens"),
                "cached_input_tokens":cached,"cache_source":cache_source,"cached_input_fraction":cached/prompt_tokens if cached is not None and prompt_tokens else None,
                "usage":usage,"timings":timings})
    if keep_events:
        rec["visible_chunk_times_s"]=visible_times
    assistant={"role":"assistant","content":full}
    if thought:
        assistant["reasoning_content"]=thought
    return rec,assistant


def run(opts):
    if opts.output.exists():
        raise ValueError("Choose a new output filename for each run")
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    key=os.environ.get(opts.key_env,"")
    client=Transport(opts.base_url,key,opts.timeout)
    counter=Transport(opts.count_base_url or opts.base_url,os.environ.get(opts.count_key_env,key) if opts.count_key_env else key,opts.timeout)
    def count(messages):
        payload={"model":opts.count_model or opts.model,"messages":messages}
        if opts.thinking=="off":
            payload["thinking"]={"type":"disabled"}
        if opts.thinking=="high":
            payload["thinking"]={"type":"enabled","budget_tokens":128}
        return int(counter.json("/v1/messages/count_tokens",payload)["input_tokens"])
    target=opts.target_input or opts.context-opts.reserve
    if not 256 <= target <= opts.context-opts.max_output:
        raise ValueError("Input target must leave room for output")
    report={"schema_version":1,"started":utc(),"model":opts.model,"context_ceiling":opts.context,
            "target_input":target,"max_output_per_turn":opts.max_output,"thinking_request":opts.thinking,"marker":opts.marker,
            "turns":[],"passed":False,"checks":{}}
    atomic_json(opts.output,report)
    try:
        first, codes, bay, calibration=calibrated_ledger(opts.context,target,opts.marker,count)
        report.update({"calibration":calibration,"expected_receipts":codes,"expected_middle_bay":bay,"ledger_sha256":digest(first)})
        messages=[]
        questions=[first,"What is the staging location given in the Middle audit entry? Reply only with its exact identifier.",
                   "Write a handoff of 60 to 75 words for an incoming inspector. Use the middle staging location and final audit receipt, describe what was inspected, and explain how to distinguish routine receipts from the special audit entries. Use only information from the ledger."]
        for index,question in enumerate(questions):
            messages.append(user(question))
            estimate=count(messages)
            if estimate+opts.max_output>opts.context:
                raise ValueError(f"Turn {index+1} would exceed context ceiling: {estimate}+{opts.max_output}")
            wait_for_idle(counter,opts.idle_path,opts.idle_timeout)
            turn,assistant=stream_turn(client,opts.model,messages,opts.thinking,opts.max_output)
            text=assistant["content"]
            if index==0:
                match=re.findall(r"\bR[ABC]-[0-9]{6}\b",text)==codes
            elif index==1:
                match=bay in text
            else:
                match=bay in text and codes[2] in text and 40<=len(text.split())<=95
            actual=turn["actual_input_tokens"]
            turn.update({"turn":index+1,"count_api_input":estimate,"answer_check":match,
                         "appended_actual_assistant_replies":index})
            turn["passed"]=bool(match and turn["sse_done"] and turn["finish_reason"]=="stop" and turn["first_visible_text_s"] is not None and
                                isinstance(actual,int) and actual+opts.max_output<=opts.context and (index!=0 or target-128<=actual<=target+128))
            messages.append(assistant)
            report["turns"].append(turn)
            atomic_json(opts.output,report)
            print(json.dumps({k:turn[k] for k in ("turn","passed","actual_input_tokens","cached_input_tokens","first_visible_text_s","wall_s","finish_reason")}),flush=True)
        report["checks"]={"all_answers_correct":all(t["answer_check"] for t in report["turns"]),
                          "reused_prefix_on_both_followups":all((t["cached_input_fraction"] or 0)>=.9 for t in report["turns"][1:]),
                          "cache_telemetry_available":all(t["cached_input_fraction"] is not None for t in report["turns"][1:])}
        report["passed"]=all(t["passed"] for t in report["turns"])
    except Exception as err:
        report["error"]=f"{type(err).__name__}: {err}"
    report["finished"]=utc()
    atomic_json(opts.output,report)
    return 0 if report["passed"] else 1


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-url",required=True)
    cli.add_argument("--count-base-url",help="Optional direct base URL for counting and idle checks")
    cli.add_argument("--count-model")
    cli.add_argument("--model",required=True)
    cli.add_argument("--key-env",default="FREETOKEN_PROBE_KEY")
    cli.add_argument("--count-key-env")
    cli.add_argument("--context",required=True,type=int)
    cli.add_argument("--target-input",type=int)
    cli.add_argument("--reserve",type=int,default=512)
    cli.add_argument("--max-output",type=int,default=128)
    cli.add_argument("--thinking",choices=("default","off","high"),default="default",help="default sends no thinking override")
    cli.add_argument("--marker",required=True,help="Fresh synthetic run label. Avoid reusing a marker across profiles.")
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--timeout",type=float,default=1800)
    cli.add_argument("--idle-path",help="Optional server path reporting requests.active")
    cli.add_argument("--idle-timeout",type=float,default=900)
    return run(cli.parse_args())

if __name__=="__main__":
    raise SystemExit(main())
