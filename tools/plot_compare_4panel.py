#!/usr/bin/env python3
"""Plot decode throughput of ours-engine against llama.cpp.

Numbers are read from the raw JSON in results/ (qwen35_ship_t6.json,
thread_sweep_final.json), never typed by hand. Outputs: compare_qwen_2panel.png
(default), compare_decode_2panel.png (--decode-only) and compare_4panel.png
(--full).
"""
import json
import os
import sys

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.stderr.write("matplotlib is required: pip install matplotlib\n")
    raise SystemExit(1)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
PLOT = os.path.join(ROOT, "benc_plot")

GRAY = "#8a8a8a"
GREEN = "#1f8a2a"
BLUE = "#1f6fb4"
RED = "#b00020"

plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#cccccc",
})


def load(name):
    with open(os.path.join(RES, name), "r", encoding="utf-8") as f:
        return json.load(f)


def panel_tag(ax, letter, title):
    ax.set_title("%s  %s" % (letter, title), loc="left", pad=6)


def source_note(ax, text):
    """Kept for reference only. Source paths are not printed on the figures."""
    return


# decode panels

def draw_qwen_decode(ax, letter):
    ship = load("qwen35_ship_t6.json")
    x = list(range(1, len(ship["ours_raw"]) + 1))
    ax.plot(x, ship["ours_raw"], marker="o", ms=3.2, lw=1.5, color=GREEN, label="Ours")
    ax.plot(x, ship["llama_raw"], marker="s", ms=2.8, lw=1.3, color=GRAY, label="llama.cpp")
    panel_tag(ax, letter, "Qwen3.5-0.8B Q4_0, 48 new tokens, 6 threads")
    ax.set_xlabel("interleaved round")
    ax.set_ylabel("decode throughput (tok/s)")
    top = max(max(ship["ours_raw"]), max(ship["llama_raw"]))
    ax.set_ylim(0, top * 1.30)
    ax.set_xlim(0.5, len(x) + 0.5)
    ratios = ship["paired_ratios"]
    wins = sum(1 for r in ratios if r >= 1.0)
    ax.annotate(
        "paired median ratio %.3f\nours %.2f tok/s, llama %.2f tok/s\n%d of %d rounds at or above 1.00"
        % (ship["paired_decode_ratio_median"], ship["ours_decode_median"],
           ship["llama_tg_median"], wins, len(ratios)),
        xy=(0.03, 0.06), xycoords="axes fraction", fontsize=7.0, color="#222222")
    ax.legend(loc="upper right", ncol=2)
    source_note(ax, "results/qwen35_ship_t6.json, greedy, 16 rounds")


def draw_tiny_decode(ax, letter):
    rows = sorted(load("thread_sweep_final.json")["rows"], key=lambda r: r["threads"])
    t = [r["threads"] for r in rows]
    last = rows[-1]
    ax.plot(t, [r["ours_decode_tps"] for r in rows], marker="o", ms=4.0, lw=1.6,
            color=GREEN, label="Ours")
    ax.plot(t, [r["llama_tg64_tps"] for r in rows], marker="s", ms=3.4, lw=1.3,
            color=GRAY, label="llama.cpp tg64")
    panel_tag(ax, letter, "TinyStories 15M Q4_0, 64 new tokens")
    ax.set_xlabel("threads")
    ax.set_ylabel("decode throughput (tok/s)")
    ax.set_xticks(t)
    ax.set_ylim(0, max(r["llama_tg64_tps"] for r in rows) * 1.30)
    ax.annotate(
        "at %d threads ours %.0f vs llama %.0f tok/s\nratio %.2f"
        % (last["threads"], last["ours_decode_tps"], last["llama_tg64_tps"],
           last["decode_ratio_ours_over_llama"]),
        xy=(0.03, 0.06), xycoords="axes fraction", fontsize=7.0, color="#222222")
    ax.legend(loc="upper left")
    source_note(ax, "results/thread_sweep_final.json, 5 runs per point")


# prefill panels

def draw_qwen_prefill(ax, letter):
    pref = load("qwen35_prefill_pooled.json")
    n = len(pref["chunked_raw"])
    x = list(range(1, n + 1))
    ax.plot(x, pref["chunked_raw"], marker="o", ms=3.2, lw=1.5, color=GREEN,
            label="Ours, chunked 64-token GEMM")
    ax.plot(x, pref["pertoken_raw"], marker="^", ms=2.8, lw=1.2, ls=":",
            color=BLUE, label="Ours, per-token (old path)")
    ax.plot(x, pref["llama_raw"], marker="s", ms=2.8, lw=1.3, color=GRAY,
            label="llama.cpp pp512")
    panel_tag(ax, letter, "Qwen3.5-0.8B Q4_0, 521-token prompt")
    ax.set_xlabel("interleaved round")
    ax.set_ylabel("prefill throughput (tok/s)")
    ax.set_ylim(0, max(pref["llama_raw"]) * 1.30)
    ax.set_xlim(0.5, n + 0.5)
    ax.annotate(
        "chunked %.1f vs llama %.1f tok/s\nratio %.2f, per-token ratio %.2f"
        % (pref["chunked_median"], pref["llama_median"], pref["chunk_vs_llama"],
           pref["pertoken_median"] / pref["llama_median"]),
        xy=(0.03, 0.06), xycoords="axes fraction", fontsize=7.0, color="#222222")
    ax.legend(loc="upper right")
    source_note(ax, "results/qwen35_prefill_pooled.json, 12 rounds over 2 sessions")


def draw_tiny_prefill(ax, letter):
    rows = sorted(load("thread_sweep_final.json")["rows"], key=lambda r: r["threads"])
    t = [r["threads"] for r in rows]
    last = rows[-1]
    ax.plot(t, [r["ours_prefill_tps"] for r in rows], marker="o", ms=4.0, lw=1.6,
            color=GREEN, label="Ours, prompt per token")
    ax.plot(t, [r["llama_pp25_tps"] for r in rows], marker="s", ms=3.4, lw=1.3,
            color=GRAY, label="llama.cpp pp25 (batched)")
    panel_tag(ax, letter, "TinyStories 15M Q4_0, 25-token prompt")
    ax.set_xlabel("threads")
    ax.set_ylabel("prefill throughput (tok/s)")
    ax.set_xticks(t)
    ax.set_ylim(0, max(r["llama_pp25_tps"] for r in rows) * 1.30)
    ax.annotate(
        "at %d threads ours %.0f vs llama %.0f tok/s\nratio %.3f"
        % (last["threads"], last["ours_prefill_tps"], last["llama_pp25_tps"],
           last["prefill_ratio_ours_over_llama"]),
        xy=(0.03, 0.06), xycoords="axes fraction", fontsize=7.0, color="#222222")
    ax.annotate(
        "protocol differs: ours ingests one token at a time\nllama.cpp batches the prompt as one GEMM",
        xy=(0.30, 0.42), xycoords="axes fraction", fontsize=6.4, color=RED)
    ax.legend(loc="upper left")
    source_note(ax, "results/thread_sweep_final.json, comparison not equivalent")


# figures

def qwen_figure():
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4))
    fig.suptitle("Qwen3.5-0.8B Q4_0 against llama.cpp, 6 threads, interleaved rounds",
                 fontsize=10.5, fontweight="bold", y=0.99)
    draw_qwen_decode(axes[0], "(a)")
    draw_qwen_prefill(axes[1], "(b)")
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.92])
    out = os.path.join(PLOT, "compare_qwen_2panel.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved %s" % out)


def decode_figure():
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4))
    fig.suptitle("Decode throughput against llama.cpp, same model file and same thread count",
                 fontsize=10.5, fontweight="bold", y=0.99)
    draw_qwen_decode(axes[0], "(a)")
    draw_tiny_decode(axes[1], "(b)")
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.92])
    out = os.path.join(PLOT, "compare_decode_2panel.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved %s" % out)


def full_figure():
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.8))
    fig.suptitle(
        "OURS ENGINE against llama.cpp: same model file, same thread count, interleaved rounds",
        fontsize=10.5, fontweight="bold", y=0.975)
    draw_qwen_decode(axes[0][0], "(a)")
    draw_qwen_prefill(axes[0][1], "(b)")
    draw_tiny_decode(axes[1][0], "(c)")
    draw_tiny_prefill(axes[1][1], "(d)")
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.945])
    out = os.path.join(PLOT, "compare_4panel.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved %s" % out)


def main():
    args = sys.argv[1:]
    if "--full" in args:
        full_figure()
    elif "--decode-only" in args:
        decode_figure()
    else:
        qwen_figure()


if __name__ == "__main__":
    main()
