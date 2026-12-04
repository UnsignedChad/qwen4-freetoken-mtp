"""Render the RTX 3090 DFlash2 and MTP comparison from the public receipts.

Run python generate_dflash2_figure.py. Requires matplotlib. The default
1800-by-1540 PNG is saved beside the input JSON and this script.
"""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT, DPI = 1800, 1540, 150
PAPER = "#fbfaf6"
INK, MUTED = "#172f3b", "#405660"
TEAL, BLUE, GRAY = "#00756d", "#3d637b", "#617784"
RULE, PALE, BAND = "#bccbc9", "#e8eeeb", "#eaf1ee"
ARMS = (
    ("dflash2_learned_57344", "Tuned DFlash2", TEAL),
    ("dflash2_mean_57344", "Initial DFlash2", BLUE),
    ("mtp_2_57344", "Two-step MTP", GRAY),
)


def positive_numbers(rows, field):
    values = [row[field] for row in rows]
    if not values or any(not isfinite(v) or v <= 0 for v in values):
        raise ValueError(f"Expected positive measurements in {field}")
    return values


def speed_rows(data):
    rows = []
    for key, name, color in ARMS:
        arm = data["benchmarks"][key]
        if arm["config"]["context"] != 57344:
            raise ValueError(f"Unexpected benchmark context for {key}")
        workloads = arm["workloads"]
        replay = [run for run in workloads["public_replay"] if run["kind"] == "short"]
        warm = workloads["warm_response"]
        if len(replay) != 3 or len(warm) != 3:
            raise ValueError(f"{key} requires three runs of each workload")
        if any((run["prompt"], run["output"]) != (60, 160) for run in [*replay, *warm]):
            raise ValueError(f"{key} has a different workload")
        decode = median(positive_numbers(replay, "decode"))
        reply = median(positive_numbers(warm, "wall_s"))
        if (not isclose(decode, arm["medians"]["public_short_decode_tps"]) or
                not isclose(reply, arm["medians"]["warm_wall_s"])):
            raise ValueError(f"Run medians disagree with the summary for {key}")
        rows.append((name, color, decode, reply))
    return rows


def context_rows(data):
    rungs = data["context_profiles"]["mtp_2_int8"]["rungs"]
    result = []
    for budget in (131072, 188416):
        rung = next(r for r in rungs if r["requested"] == budget)
        turns = rung["turns"]
        if (not rung["passed"] or rung["reserved"] != budget or len(turns) != 3
                or any(not turn["passed"] for turn in turns)):
            raise ValueError(f"Expected three passing turns at {budget}")
        times = positive_numbers(turns, "wall_s")
        max_input = max(positive_numbers(turns, "actual_prompt_tokens"))
        if max_input > budget:
            raise ValueError(f"Input exceeds the {budget}-token KV allocation")
        result.append((budget, max_input, times, positive_numbers(turns, "output_tokens")))
    return result


def render(data, machine, output):
    speeds, contexts = speed_rows(data), context_rows(data)
    recall = next(row for row in data["benchmarks"]["dflash2_learned_57344"]["recall_51k"]
                  if row["verified"] and row["cache"] > 0)
    compact = data["context_profiles"]["mtp_2_int8"]
    failed = next(row for row in compact["rungs"] if row["requested"] == compact["next_failed_actual_chat"])
    if failed["passed"] or failed["failure"] != "prefill_out_of_memory":
        raise ValueError("Expected the first failed INT8 conversation to run out of memory during prefill")
    hardware = machine["hardware"]
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    def label(x, y, value, size, color=INK, *, weight="normal", align="left"):
        return ax.text(x, y, value, ha=align, va="center", color=color,
                       fontsize=size * 72 / DPI, fontfamily="DejaVu Sans", weight=weight)

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, linewidth=0, facecolor=color))

    def rule(y):
        rect(76, y, WIDTH - 152, 2, RULE)

    left, right = 76, WIDTH - 76
    label(left, 95, f"{machine['model']} on one {machine['gpu']}", 80, weight="bold")
    label(left, 198, f"{machine['vram_gib']} GiB VRAM   ·   {hardware['cpu']}   ·   "
          f"{hardware['installed_ram_gib']} GiB RAM", 46, MUTED)
    label(left, 260, f"{hardware['ngram_table_gib']:.2f} GiB n-gram table on {hardware['ngram_storage']}"
          f"   ·   {machine['target_quantization']}", 41, MUTED)
    rule(314)

    label(left, 390, "Generating 160 tokens of code", 68, weight="bold")
    label(left, 459, "60 input tokens  ·  57,344-token context  ·  Median of 3 runs per test",
          40, MUTED)

    bars_x, numbers_x, bar_width = 617, 1218, 375
    label(left, 555, "Draft method", 43, MUTED)
    label(bars_x, 555, "Replay decode (tok/s)", 43, MUTED)
    label(right, 555, "Warm streaming reply", 43, MUTED, align="right")
    rule(592)
    max_rate = max(row[2] for row in speeds)
    for i, (name, color, rate, wall) in enumerate(speeds):
        y = 654 + i * 97
        label(left, y, name, 57, color if i == 0 else INK, weight="bold" if i == 0 else "normal")
        rect(bars_x, y - 11, bar_width, 22, PALE)
        rect(bars_x, y - 11, bar_width * rate / max_rate, 22, color)
        label(numbers_x, y, f"{rate:.1f}", 62, color, weight="bold", align="right")
        label(right, y, f"{wall:.2f} s", 62, color if i == 0 else INK, weight="bold", align="right")

    label(left, 937, f"Tuned DFlash2, {recall['input'] // 1000}K cached recall · "
          f"{recall['first']:.2f} s first text · {recall['output']} tokens in {recall['wall']:.2f} s",
          38, TEAL, weight="bold")

    rect(0, 1008, WIDTH, HEIGHT - 1008, BAND)
    label(left, 1071, "Long chats with two-step MTP", 66, weight="bold")
    label(left, 1139, "INT8 KV cache  ·  Full reply times for three consecutive turns", 40, MUTED)
    headings = [(left, "KV budget", "left"), (682, "Largest input", "right"),
                (1014, "Cold reply", "right"), (1382, "Follow-up 1", "right"),
                (right, "Follow-up 2", "right")]
    for x, text, align in headings:
        label(x, 1213, text, 43, MUTED, align=align)
    rule(1247)
    for i, (budget, actual, times, _) in enumerate(contexts):
        y = 1299 + i * 84
        values = [f"{budget:,}", f"{actual:,}", *(f"{v:.2f} s" for v in times)]
        for (x, _, align), text in zip(headings, values):
            label(x, y, text, 53, weight="bold", align=align)
    lengths = [" / ".join(map(str, row[3])) for row in contexts]
    label(left, 1451, f"Reply lengths at 131K were {lengths[0]} tokens. At 188K they were {lengths[1]}.",
          34, MUTED)
    label(left, 1498, f"With a {failed['reserved']:,}-token KV budget, prefill ran out of GPU memory.", 34, MUTED)

    fig.savefig(output, dpi=DPI, facecolor=PAPER, metadata={
        "Title": f"{machine['model']} on one {machine['gpu']}",
        "Description": "Matched DFlash2 and MTP short-code measurements and separate two-step MTP INT8 KV context tests.",
    })
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "dflash2-results.json")
    parser.add_argument("--hardware", type=Path, default=HERE / "public-benchmark.json")
    parser.add_argument("--output", type=Path, default=HERE / "dflash2-rtx3090.png")
    args = parser.parse_args()
    render(json.loads(args.data.read_text(encoding="utf-8")),
           json.loads(args.hardware.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
