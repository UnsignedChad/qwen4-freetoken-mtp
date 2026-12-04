"""Generate the Qwen4 benchmark figure from the included public data.

Usage: python generate_figure.py [public-benchmark.json] [figure.png]
Requires matplotlib. Roboto is preferred, with DejaVu Sans as the fallback.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parent
INK, SECONDARY = "#152a39", "#445866"
PAPER, RULE = "#f8faf9", "#cbd4d7"
COLORS = ["#697c89", "#007469", "#7860a0", "#304d91"]

def validate(data):
    methods = data["methods"]
    if data["schema_version"] != 3 or len(methods) != 4:
        raise ValueError("Expected schema version 3 and four benchmark methods")
    for subset, field in [("short", "decode_tokens_per_second"), ("long", "end_to_end_seconds")]:
        first = methods[0][subset]
        for method in methods:
            run = method[subset]
            values = run[field]
            if (not values or not all(isinstance(v, (float,int)) and math.isfinite(v) and v > 0 for v in values)
                or (run["prompt_tokens"],run["output_tokens"],len(values)) !=
                   (first["prompt_tokens"],first["output_tokens"],len(first[field]))):
                raise ValueError("Each panel requires comparable workloads with positive measurements")
    return methods

def figure(data, output):
    methods = validate(data)
    names = [m["name"] for m in methods]
    if len({m["configured_context_tokens"] for m in methods if m["implementation"] == "llama.cpp"}) != 1:
        raise ValueError("llama.cpp methods must have the same configured context for this layout")
    context = {m["profile"]:m["configured_context_tokens"] for m in methods}
    try:
        font_manager.findfont("Roboto", fallback_to_default=False)
        font = "Roboto"
    except ValueError:
        font = "DejaVu Sans"
    plt.rcParams.update({"font.family":font,"axes.unicode_minus":False,"svg.fonttype":"none"})
    fig = plt.figure(figsize=(10.4,10.1),dpi=200,facecolor=PAPER)

    def label(x, y, value, size, color=INK, weight="normal", **other):
        return fig.text(x, y, value, fontsize=size, color=color, weight=weight, va="center", **other)

    def rule(y):
        fig.add_artist(Line2D([.052,.948],[y,y],transform=fig.transFigure,color=RULE,lw=.9))

    hw = data["hardware"]
    notes = data["measurement_conditions"]
    label(.052,.951,f"{data['model']} on an {data['gpu']}",29,weight="bold")
    label(.052,.895,f"{hw['cpu']} ({hw['physical_cores']}C/{hw['logical_threads']}T)    ·    {hw['installed_ram_gib']} GiB RAM    ·    {data['vram_gib']} GiB VRAM",16,SECONDARY)
    label(.052,.858,f"{data['target_quantization']}    ·    {hw['ngram_table_gib']:.2f} GiB n-gram table on {hw['ngram_storage']}",14.7,SECONDARY)
    rule(.822)

    def panel(y, height, title, workload, field, unit, tick_step, width_scale=1):
        runs=[m[workload] for m in methods]
        vals=[median(r[field]) for r in runs]
        n=len(runs[0][field])
        label(.052,y+height+.095,title,22,weight="bold")
        detail=f"{runs[0]['prompt_tokens']:,} input  /  {runs[0]['output_tokens']:,} output tokens"
        aggregate=f"median of {n} runs" if n!=1 else "one run per method"
        label(.052,y+height+.052,detail+"    ·    "+aggregate,15,SECONDARY)
        ax=fig.add_axes([.368,y,.580,height],facecolor=PAPER)
        bound=math.ceil(max(vals)/tick_step)*tick_step
        ax.set_xlim(0,bound*max(width_scale, 1.28))
        ax.set_ylim(-.57,len(methods)-.43)
        ax.set_xticks(list(range(0,bound+1,tick_step)))
        ax.tick_params(axis="x",labelsize=11.5,colors=SECONDARY,length=0,pad=3)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x",color=RULE,linewidth=.72)
        ax.set_axisbelow(True)
        for i,(name,value,color) in enumerate(zip(names,vals,COLORS)):
            row=len(methods)-1-i
            ax.barh(row,value,height=.47,color=color,zorder=2)
            ly=y+height*(row+.57)/(len(methods)+.14)
            label(.052,ly,name,15,weight="medium")
            precision=1 if unit=="tok/s" else 2
            text=f"{value:.{precision}f} {unit}"
            ax.annotate(text,xy=(value,row),xytext=(5,0),textcoords="offset points",
                        ha="left",va="center",fontsize=15,color=INK,weight="bold",clip_on=False)
        return ax

    panel(.554,.158,"Short prompt · decode speed","short","decode_tokens_per_second","tok/s",50,1.24)
    label(.052,.507,notes["short_note"],13.4,SECONDARY)
    rule(.472)
    panel(.202,.163,"Long prompt · end-to-end latency","long","end_to_end_seconds","s",10,1.28)
    label(.052,.148,notes["long_note"],14.4,INK,weight="medium")
    rule(.112)
    if context["baseline"] != context["native_mtp"] or context["baseline"] != context["fused_mtp"]:
        raise ValueError("Expected the baseline, native MTP and fused MTP profiles to share a context limit")
    label(.052,.077,f"Context limits   /   offload {context['offload_mtp']:,}  ·  other profiles {context['baseline']:,} tokens",15.2,weight="medium")
    label(.052,.036,f"llama.cpp {data['runtimes']['llama.cpp']}   /   FreeToken {data['runtimes']['FreeToken']}   /   MTP = multi-token prediction",11.6,SECONDARY)
    fig.savefig(output,dpi=200,facecolor=PAPER,metadata={"Title":f"{data['model']} inference on an {data['gpu']}","Description":"Decode rate and request latency for four configurations."})
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path,nargs="?",default=BASE/"public-benchmark.json")
    parser.add_argument("output",type=Path,nargs="?",default=BASE/"qwen4-rtx3090.png")
    args=parser.parse_args()
    figure(json.loads(args.data.read_text(encoding="utf-8")),args.output)

if __name__=="__main__":
    main()
