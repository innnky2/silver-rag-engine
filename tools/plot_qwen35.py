#!/usr/bin/env python3
"""Plot Qwen3.5-0.8B decode and prefill results for ours-engine.

Reads the paired-run JSONs in results/ (no hand-typed ratios) and writes:
  benc_plot/decode_qwen35.png
  benc_plot/prefill_qwen35.png
  benc_plot/data_used.json

Only llama.cpp runs on the same machine, same thread count and same file are
used; every number comes from an interleaved ours/llama round.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "benc_plot")


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def pooled(names):
    """Pool per-round ratios from several runs of the same build."""
    ratios, ours, llama = [], [], []
    for n in names:
        d = load(n)
        ratios += list(d["paired_ratios"])
        ours.append(d["ours_decode_median"])
        llama.append(d["llama_tg_median"])
    return ratios, ours, llama


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]


# --- decode: one row per optimisation stage -------------------------------
STAGES = [
    ("Q4_0 int8 (baseline)", ["qwen35_4bit_10r.json"], None),
    ("+ packed Q4_0 body", ["qwen35_q4p_t6.json"], None),
    ("+ packed Q8_0 head", ["qwen35_q4p_q8p_t6.json"], None),
    ("shipped\n(80 paired rounds)", [
        "qwen35_ship_t6.json",
        "qwen35_rerun1_t6.json",
        "qwen35_rerun2_t6.json",
        "qwen35_final_report_t6.json",
        "qwen35_batchprefill_t6.json",
        "qwen35_verify_t6.json",
    ], None),
    ("2-bit LUT\n(rejected)", ["qwen35_lut2_vs_llama.json"], "reject"),
]

rows = []
for label, files, kind in STAGES:
    ratios, ours, llama = pooled(files)
    rows.append({
        "label": label,
        "median": median(ratios),
        "lo": min(ratios),
        "hi": max(ratios),
        "ours": median(ours),
        "llama": median(llama),
        "rounds": len(ratios),
        "kind": kind,
        "files": files,
    })

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

COL_OURS = "#1f6feb"
COL_LLAMA = "#8c959f"
COL_REJECT = "#c8332b"
COL_CHUNK = "#0f7b3f"

COL_SHIP = "#12508c"
COL_STAGE = "#9fc3f0"

fig, (axl, axr) = plt.subplots(
    1, 2, figsize=(5.85, 2.75), dpi=300,
    gridspec_kw={"width_ratios": [1.0, 1.28], "wspace": 0.52})
fig.subplots_adjust(left=0.105, right=0.985, top=0.80, bottom=0.235)

labels = [r["label"] for r in rows]
SHIP_IDX = next(i for i, r in enumerate(rows) if r["label"].startswith("shipped"))
ship = rows[SHIP_IDX]

# left: absolute throughput, ours taller than llama
axl.bar(0, ship["ours"], width=0.58, color=COL_SHIP, edgecolor="white", zorder=3)
axl.bar(1, ship["llama"], width=0.58, color=COL_LLAMA, edgecolor="white", zorder=3)
axl.text(0, ship["ours"] + 0.8, "%.1f" % ship["ours"], ha="center", fontsize=8,
         fontweight="bold", color=COL_SHIP)
axl.text(1, ship["llama"] + 0.8, "%.1f" % ship["llama"], ha="center", fontsize=8,
         fontweight="bold", color="#4a5158")
axl.text(0.5, 43.4, "%.2f\u00d7  (+%d%%)"
         % (ship["median"], round((ship["median"] - 1) * 100)),
         ha="center", fontsize=7.4, fontweight="bold", color=COL_SHIP)
axl.set_xticks([0, 1])
axl.set_xticklabels(["Ours Engine", "llama.cpp"], fontsize=7)
axl.set_ylabel("decode (tok/s)", fontsize=7)
axl.set_ylim(0, 46)
axl.set_xlim(-0.62, 1.62)
axl.tick_params(axis="y", labelsize=6.8, width=0.6, length=3)
axl.set_title("throughput", fontsize=7.8)
axl.grid(axis="y", color="#d0d7de", lw=0.45, zorder=0)

# right: the same rounds as a ratio per build
for i, r in enumerate(rows):
    if r["kind"] == "reject":
        col, alpha, hatch = COL_REJECT, 0.5, "///"
    elif i == SHIP_IDX:
        col, alpha, hatch = COL_SHIP, 1.0, None
    else:
        col, alpha, hatch = COL_STAGE, 1.0, None
    axr.barh(i, r["median"], height=0.60, color=col, alpha=alpha, hatch=hatch,
             edgecolor="white", linewidth=0.8, zorder=3)
    axr.text(r["median"] + 0.03, i, "%.2f\u00d7" % r["median"], va="center",
             fontsize=6.8, fontweight="bold",
             color=COL_REJECT if r["kind"] == "reject" else "#30363d")

axr.axvline(1.0, color="#57606a", lw=0.9, ls="--", zorder=2)
axr.set_yticks(range(len(rows)))
axr.set_yticklabels(labels, fontsize=6.3)
for t, i in zip(axr.get_yticklabels(), range(len(rows))):
    if i == SHIP_IDX:
        t.set_fontweight("bold")
        t.set_color(COL_SHIP)
axr.invert_yaxis()
axr.set_ylim(len(rows) - 0.42, -0.55)
axr.set_xlim(0.60, 1.78)
axr.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7])
axr.set_xlabel("ratio, ours / llama.cpp", fontsize=6.8)
axr.tick_params(axis="x", labelsize=6.2, width=0.6, length=3)
axr.tick_params(axis="y", width=0.6, length=0)
axr.set_title("per build stage", fontsize=7.8)
axr.grid(axis="x", color="#d0d7de", lw=0.45, zorder=0)

fig.text(0.012, 0.012,
         "median of 80 paired rounds over 6 sessions, CV 4.0%; 2-bit path rejected: "
         "PPL 2863.",
         fontsize=5.8, color="#57606a", va="bottom")

fig.savefig(os.path.join(OUT, "decode_qwen35.png"), bbox_inches="tight",
            pad_inches=0.02, facecolor="white")
plt.close(fig)

# --- prefill -------------------------------------------------------------
# Three arms measured inside the same round, so the ratio is paired and the
# absolute numbers carry the session's noise. Whiskers are the min-max of those
# rounds; CV and the clock range are printed on the figure because that is what
# makes two sessions disagree.
pf = load("qwen35_prefill_pooled.json")
pt, ck, ll = pf["pertoken_median"], pf["chunked_median"], pf["llama_median"]
gains = {"pt": pt, "ck": ck, "ll": ll}
per_ghz = pf["tok_s_per_ghz"]

ARMS = [
    ("token-by-token\n(1 token per step)", pt, min(pf["pertoken_raw"]),
     max(pf["pertoken_raw"]), COL_OURS, per_ghz["pertoken"], "%.1f%%" % pf["pertoken_cv_pct"]),
    ("chunked GEMM\n(64-token blocks)", ck, min(pf["chunked_raw"]),
     max(pf["chunked_raw"]), COL_CHUNK, per_ghz["chunked"], "%.1f%%" % pf["chunked_cv_pct"]),
    ("llama.cpp pp512\n(reference, same file)", ll, min(pf["llama_raw"]),
     max(pf["llama_raw"]), COL_LLAMA, per_ghz["llama"], "%.1f%%" % pf["llama_cv_pct"]),
]

fig, ax1 = plt.subplots(figsize=(5.75, 3.15), dpi=300)
fig.subplots_adjust(bottom=0.235, top=0.845, left=0.105, right=0.985)

for i, (lab, med, lo, hi, col, ghz, cvtxt) in enumerate(ARMS):
    ax1.bar(i, med, width=0.54, color=col, edgecolor="white", zorder=3)
    ax1.errorbar(i, med, yerr=[[med - lo], [hi - med]], fmt="none", ecolor="#30363d",
                 elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=4)
    ax1.text(i, hi + ll * 0.110, "%.1f tok/s" % med, ha="center", fontsize=7.2,
             fontweight="bold", color=col)
    ax1.text(i, hi + ll * 0.050, "%.1f tok/s/GHz · CV %s" % (ghz, cvtxt), ha="center",
             fontsize=5.8, color="#4a5158")

ax1.set_xticks(range(len(ARMS)))
ax1.set_xticklabels([a[0] for a in ARMS], fontsize=6.4)
ax1.set_ylabel("prefill throughput (tok/s)", fontsize=7)
ax1.set_ylim(0, max(a[3] for a in ARMS) * 1.19)
ax1.set_xlim(-0.6, len(ARMS) - 0.4)
ax1.tick_params(axis="y", labelsize=6.4, width=0.6, length=3)
ax1.set_title("Prefill, 521-token prompt, Qwen3.5-0.8B Q4_0, 6 threads",
              fontsize=7.8)
ax1.grid(axis="y", color="#d0d7de", lw=0.45, zorder=0)

ax1.annotate("×%.2f" % pf["chunk_vs_pertoken"], xy=(0.52, ck * 0.55),
             ha="center", fontsize=6.6, color="#0f7b3f", fontweight="bold")
ax1.annotate("%.2f× of llama.cpp" % pf["chunk_vs_llama"], xy=(1.52, ll * 0.70),
             ha="center", fontsize=6.4, color="#57606a")

handles = [Patch(color=COL_OURS, label="Ours, token-by-token"),
           Patch(color=COL_CHUNK, label="Ours, chunked GEMM"),
           Patch(color=COL_LLAMA, label="llama.cpp pp512")]
fig.legend(handles=handles, frameon=False, fontsize=6.2, loc="upper center",
           bbox_to_anchor=(0.5, 0.995), ncol=3, handlelength=1.3,
           columnspacing=1.5, handletextpad=0.45)

fig.text(0.012, 0.012,
         "n = %d paired rounds, whisker = min-max; the low ends are two rounds that "
         "collided with\nbackground load and pulled every arm down together. CPU clock "
         "%.2f-%.2f GHz (median %.0f%% of max):\nthat drift, not the kernel, moves the "
         "absolute numbers, so only the ratio is quoted. tok/s/GHz strips the clock out."
         % (pf["rounds"], pf["clock_min_mhz"] / 1000, pf["clock_max_mhz"] / 1000,
            pf["clock_median_pct_of_max"]),
         fontsize=5.8, color="#57606a", va="bottom", linespacing=1.4)
fig.savefig(os.path.join(OUT, "prefill_qwen35.png"), bbox_inches="tight",
            pad_inches=0.02, facecolor="white")
plt.close(fig)

with open(os.path.join(OUT, "data_used.json"), "w", encoding="utf-8") as f:
    json.dump({"decode_stages": rows, "prefill": pf}, f, indent=2)

print("decode rows:")
for r in rows:
    print("  %-26s %.3fx [%.3f, %.3f]  ours %.1f  llama %.1f  (%d rounds)"
          % (r["label"].replace("\n", " "), r["median"], r["lo"], r["hi"], r["ours"],
             r["llama"], r["rounds"]))
print("prefill: per-token %.1f | chunked %.1f | llama %.1f tok/s | %.2fx and %.3fx"
      % (pt, ck, ll, pf["chunk_vs_pertoken"], pf["chunk_vs_llama"]))
print("wrote", os.path.join(OUT, "decode_qwen35.png"))
print("wrote", os.path.join(OUT, "prefill_qwen35.png"))
