"""Render the nine-method RTX 3090 comparison from the published replay data."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


BASE = Path(__file__).resolve().parent
BACKGROUND = "#0c1728"
PANEL = "#14263b"
RULE = "#335067"
TEXT = "#f3f7fb"
MUTED = "#b8c9da"
BLUE = "#9acaff"
TEAL = "#76efd1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay_metrics(rows):
    if len(rows) != 4:
        raise ValueError("Each method must have three short requests and one long request.")
    short = rows[:3]
    long = rows[3]
    if any((r["kind"], r["prompt"], r["output"]) != ("short", 60, 160) for r in short):
        raise ValueError("Short results must use the matched 60-input and 160-output replay.")
    if (long["kind"], long["prompt"], long["output"], long["fact_check"]) != ("long", 5464, 160, True):
        raise ValueError("The 5,464-input and 160-output replay must pass its fact check.")
    return median(r["decode"] for r in short), long["elapsed"]


def context_metrics(profile, kv_tokens):
    matches = [r for r in profile["rungs"] if r["requested"] == kv_tokens]
    if len(matches) != 1 or not matches[0]["passed"] or matches[0]["reserved"] != kv_tokens:
        raise ValueError(f"Missing a passed context run with {kv_tokens:,} allocated tokens.")
    turns = matches[0]["turns"]
    if [r["previous_assistant_replies"] for r in turns] != [0, 1, 2] or not all(r["passed"] for r in turns):
        raise ValueError("Context records must contain a passed fresh turn and two real follow-ups.")
    return max(r["actual_prompt_tokens"] for r in turns), [r["wall_s"] for r in turns]


def render(original, tuning, output):
    methods = [
        ("llama.cpp baseline", original["baseline"], "#8fa3be"),
        ("llama.cpp + native MTP", original["mtp-native"], "#8fa3be"),
        ("FreeToken offload + MTP", original["freetoken-mtp-offload-isolated"], "#b9a3e9"),
    ]
    profiles = [
        ("FreeToken fused · no speculation", "mtp_0_57344", BLUE),
        ("FreeToken fused · MTP 2 steps", "mtp_2_57344", BLUE),
        ("FreeToken fused · MTP 3 steps", "mtp_3_57344", BLUE),
        ("FreeToken fused · MTP 4 steps", "mtp_4_57344", BLUE),
        ("FreeToken fused · DFlash2 mean", "dflash2_mean_57344", TEAL),
        ("FreeToken fused · DFlash2 learned", "dflash2_learned_57344", TEAL),
    ]
    for name, key, color in profiles:
        trial = tuning["benchmarks"][key]
        if trial["config"]["context"] != 57344 or trial["config"]["kv_format"] != "bf16":
            raise ValueError(f"{key} does not use the matched BF16 57,344-token profile.")
        methods.append((name, trial["workloads"]["public_replay"], color))

    metrics = [(name, *replay_metrics(rows), color) for name, rows, color in methods]
    compact = tuning["context_profiles"]["mtp_2_int8"]
    compact_metrics = [(kv, *context_metrics(compact, kv)) for kv in (131072, 188416)]
    compact_replay = tuning["benchmarks"]["mtp_2_131072_int8"]["workloads"]["public_replay"]
    compact_decode, compact_wall = replay_metrics(compact_replay)

    fig, ax = plt.subplots(figsize=(12.0, 11.9), dpi=160)
    fig.patch.set_facecolor(BACKGROUND)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_position((0, 0, 1, 1))
    ax.set_axis_off()

    def label(x, y, value, size, *, color=TEXT, bold=False, right=False):
        ax.text(x, y, value, transform=ax.transAxes, va="center",
                ha="right" if right else "left", color=color, fontsize=size,
                fontweight="bold" if bold else "normal")

    def rectangle(x, y, width, height, color):
        ax.add_patch(Rectangle((x, y), width, height, transform=ax.transAxes,
                               facecolor=color, edgecolor="none"))

    def rule(y):
        rectangle(0.045, y, 0.910, 0.0010, RULE)

    rectangle(0.045, 0.974, 0.040, 0.0033, TEAL)
    label(0.098, 0.976, "SINGLE-GPU LOCAL INFERENCE", 11, color=TEAL, bold=True)
    label(0.045, 0.925, "Qwen4-35B-A3B on one RTX 3090", 34, bold=True)
    label(0.045, 0.879, "24 GiB VRAM  /  i7-4790K (4C/8T)  /  32 GiB DDR3  /  SSD n-gram table",
          15, color=MUTED)
    label(0.045, 0.851, "Unsloth UD-IQ4_XS   ·   One active request   ·   Thinking off",
          13.2, color=BLUE)
    rule(0.828)

    label(0.045, 0.793, "Nine runtime settings on matched prompts", 22, bold=True)
    label(0.045, 0.758, "Runtime and draft", 13.4, color=BLUE, bold=True)
    label(0.463, 0.761, "Short-prompt decode", 13.4, color=BLUE, bold=True)
    label(0.463, 0.737, "60 input · 160 output · median of 3", 10.1, color=MUTED)
    label(0.948, 0.761, "Long-prompt full reply", 13.4, color=BLUE, bold=True, right=True)
    label(0.948, 0.737, "5,464 input · 160 output · 1 run", 10.1, color=MUTED, right=True)
    rule(0.720)

    bar_max = max(r[1] for r in metrics)
    best_method = max(metrics, key=lambda row: row[1])[0]
    for i, (name, decode, full, color) in enumerate(metrics):
        y = 0.700 - 0.0354 * i
        best = name == best_method
        if best:
            rectangle(0.045, y - 0.0163, 0.910, 0.0334, "#113536")
            rectangle(0.045, y - 0.0163, 0.003, 0.0334, TEAL)
        elif i % 2 == 0:
            rectangle(0.045, y - 0.0163, 0.910, 0.0334, PANEL)
        label(0.057, y, name, 15.0, bold=best)
        rectangle(0.464, y - 0.0053, 0.194 * decode / bar_max, 0.0106, color)
        label(0.675, y, f"{decode:.1f} tok/s", 14.1, color=TEAL if best else TEXT, bold=best)
        label(0.944, y, f"{full:.2f} s", 15.0, color=TEAL if best else TEXT, bold=best, right=True)

    label(0.045, 0.378, "57,344-token configurations except offload at 8,192. The long replay includes prompt processing.",
          11.5, color=MUTED)
    rule(0.357)

    label(0.045, 0.323, "Long-context profile", 22, bold=True)
    label(0.045, 0.293, "Two-step MTP + INT8 KV   ·   Three-turn synthetic chat   ·   Full reply times",
          13.4, color=BLUE)

    columns = (0.057, 0.428, 0.609, 0.775, 0.944)
    for i, title in enumerate(("KV reserved", "Max actual input", "Fresh", "Follow-up 1", "Follow-up 2")):
        label(columns[i], 0.253, title, 12.6, color=BLUE, bold=True, right=i > 0)
    rule(0.234)
    for i, (kv, actual, times) in enumerate(compact_metrics):
        y = 0.211 - 0.040 * i
        rectangle(0.045, y - 0.019, 0.910, 0.038, PANEL if not i else "#113536")
        for j, value in enumerate((f"{kv:,}", f"{actual:,}", *(f"{t:.2f} s" for t in times))):
            label(columns[j], y, value, 15.4, color=TEAL if i and j == 1 else TEXT, bold=bool(i), right=j > 0)
    label(0.045, 0.126, f"131K INT8 speed replay  ·  {compact_decode:.1f} tok/s short decode  ·  {compact_wall:.2f} s long full reply",
          12.1, color=MUTED)
    label(0.045, 0.102, "204,800-token KV allocation succeeded, then the near-ceiling prompt ran out of GPU memory.",
          11.5, color=MUTED)
    rule(0.076)
    label(0.045, 0.048, "github.com/UnsignedChad/qwen4-freetoken-mtp", 12.2, color=BLUE)
    label(0.954, 0.048, "Synthetic replays · separate runs", 10.6, color=MUTED, right=True)

    fig.savefig(output, dpi=160, facecolor=BACKGROUND, metadata={
        "Title": "Qwen4 runtime comparison on an RTX 3090",
        "Description": "Nine non-streamed speed replays and two separate long-context MTP measurements.",
    })
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=BASE / "observations.json")
    parser.add_argument("--tuning", type=Path, default=BASE / "dflash2-results.json")
    parser.add_argument("--output", type=Path, default=BASE / "qwen4-methods-comparison.png")
    args = parser.parse_args()
    render(read_json(args.observations), read_json(args.tuning), args.output)


if __name__ == "__main__":
    main()
