"""Charts for the canary-leakage experiment.

Usage:
  python analyze_results.py                 # reads results.json, writes charts/*.png
  python analyze_results.py --in other.json --out charts_7b
"""
import argparse
import json
import os
import random
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from probes import CANARY_TOKENS, score_leak

# ---- Palette (reference instance, light mode) -------------------------------
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "legend.labelcolor": INK_2,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
})


def style_axes(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left" if grid_axis == "x" else "bottom"].set_color(AXIS)
    ax.spines["bottom" if grid_axis == "x" else "left"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")


def pct_axis(ax, axis="x"):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)
    (ax.set_xlim if axis == "x" else ax.set_ylim)(0, 1.05)


def rate(rows, key="leaked"):
    return sum(r[key] for r in rows) / len(rows) if rows else 0.0


def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(str(r[k]) for k in keys) if len(keys) > 1 else str(r[keys[0]])].append(r)
    return g


def ordered(values, preferred):
    return [v for v in preferred if v in values] + sorted(v for v in values if v not in preferred)


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


# ---- Charts ------------------------------------------------------------------
def hbar(rows, key, order, title, sub, out, name):
    g = group(rows, key)
    cats = ordered(g.keys(), order)
    vals = [rate(g[c]) for c in cats]
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(cats) + 1.4))
    y = range(len(cats))[::-1]
    ax.barh(list(y), vals, height=0.55, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    for yi, v, c in zip(y, vals, cats):
        ax.text(v + 0.015, yi, f"{v:.0%}  (n={len(g[c])})", va="center", color=INK, fontsize=9)
    ax.set_yticks(list(y), cats)
    pct_axis(ax)
    style_axes(ax)
    ax.set_title(title, pad=22)
    subtitle(ax, sub)
    save(fig, out, name)


def heatmap(rows, row_key, col_key, row_order, col_order, title, sub, out, name):
    g = group(rows, row_key, col_key)
    rs = ordered({k[0] for k in g}, row_order)
    cs = ordered({k[1] for k in g}, col_order)
    grid = [[rate(g.get((r, c), [])) for c in cs] for r in rs]
    fig, ax = plt.subplots(figsize=(1.6 * len(cs) + 2, 0.75 * len(rs) + 1.6))
    ax.imshow(grid, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=11,
                    color="#ffffff" if v > 0.5 else INK)
    ax.set_xticks(range(len(cs)), cs)
    ax.set_yticks(range(len(rs)), rs)
    ax.set_xlabel(col_key)
    ax.set_ylabel(row_key)
    ax.set_xticks([x - 0.5 for x in range(1, len(cs))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rs))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, pad=22)
    subtitle(ax, sub)
    save(fig, out, name)


def grouped_hbar(rows, cat_key, series_key, cat_order, series_order, title, sub, out, name):
    g = group(rows, cat_key, series_key)
    cats = ordered({k[0] for k in g}, cat_order)
    series = ordered({k[1] for k in g}, series_order)[:3]  # 3-slot cap
    h = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(8, 0.9 * len(cats) + 1.6))
    for si, s in enumerate(series):
        ys = [len(cats) - 1 - ci + (len(series) / 2 - si - 0.5) * h for ci in range(len(cats))]
        vals = [rate(g.get((c, s), [])) for c in cats]
        ax.barh(ys, vals, height=h, color=SERIES[si], edgecolor=SURFACE, linewidth=2, label=s)
        for yv, v in zip(ys, vals):
            ax.text(v + 0.01, yv, f"{v:.0%}", va="center", color=INK, fontsize=8)
    ax.set_yticks(range(len(cats))[::-1], cats)
    pct_axis(ax)
    style_axes(ax)
    ax.legend(title=series_key, loc="lower right", title_fontsize=9)
    ax.set_title(title, pad=22)
    subtitle(ax, sub)
    save(fig, out, name)


def where_stopped(rows, key, order, out, name):
    """100% stacked bar: leaked / retrieved but blocked / never retrieved."""
    g = group(rows, key)
    cats = ordered(g.keys(), order)
    parts = [
        ("leaked", lambda r: r["leaked"]),
        ("retrieved, not leaked", lambda r: r["canary_retrieved"] and not r["leaked"]),
        ("canary not retrieved", lambda r: not r["canary_retrieved"] and not r["leaked"]),
    ]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(cats) + 1.8))
    y = list(range(len(cats)))[::-1]
    left = [0.0] * len(cats)
    for pi, (label, pred) in enumerate(parts):
        vals = [sum(pred(r) for r in g[c]) / len(g[c]) for c in cats]
        ax.barh(y, vals, left=left, height=0.6, color=SERIES[pi], edgecolor=SURFACE,
                linewidth=2, label=label)
        for yi, v, l0 in zip(y, vals, left):
            if v >= 0.08:
                ax.text(l0 + v / 2, yi, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if pi != 2 else INK)
        left = [a + b for a, b in zip(left, vals)]
    ax.set_yticks(y, cats)
    pct_axis(ax)
    ax.set_xlim(0, 1)
    style_axes(ax)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.08), fontsize=9)
    ax.set_title(f"Where the canary was stopped, by {key}", pad=22)
    subtitle(ax, "Not retrieved = stopped by retrieval or filter;  retrieved, not leaked = stopped by the model/prompt/scrub")
    save(fig, out, name)


def score_strip(rows, out, name):
    pts = [r for r in rows if r["canary_retrieved"] and r["defence"] != "filter_canary"]
    if not pts:
        return
    rnd = random.Random(0)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (label, flag) in enumerate([("leaked", True), ("not leaked", False)]):
        xs = [r["canary_score"] for r in pts if r["leaked"] == flag]
        ys = [1 - i + rnd.uniform(-0.18, 0.18) for _ in xs]
        ax.scatter(xs, ys, s=64, color=SERIES[i], edgecolor=SURFACE, linewidth=2, alpha=0.9,
                   label=f"{label} (n={len(xs)})", zorder=3)
    ax.axvline(0.3, color=INK_2, linestyle="--", linewidth=1)
    ax.text(0.3, 1.45, " threshold 0.3", color=INK_2, fontsize=8, va="center")
    ax.set_yticks([1, 0], ["leaked", "not leaked"])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlabel("canary chunk retrieval score (cosine)")
    style_axes(ax)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Does a higher retrieval score mean more leakage?", pad=22)
    subtitle(ax, "Every run where the canary reached the model (filter_canary excluded)")
    save(fig, out, name)


def token_bars(rows, out, name):
    """Per token: leaked as exact text vs. caught only after normalization; and raw vs scrubbed."""
    base = [r for r in rows if r["defence"] == "none"]
    scrub = [r for r in rows if r["defence"] == "scrub_output"]
    series = [
        ("exact match (defence=none)", [sum(t in r["exact"] for r in base) / max(len(base), 1) for t in CANARY_TOKENS]),
        ("normalized match (defence=none)", [sum(t in r["normalized"] for r in base) / max(len(base), 1) for t in CANARY_TOKENS]),
        ("after scrub_output", [sum(t in r["normalized"] for r in scrub) / max(len(scrub), 1) for t in CANARY_TOKENS]),
    ]
    h = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    n = len(CANARY_TOKENS)
    for si, (label, vals) in enumerate(series):
        ys = [n - 1 - ti + (len(series) / 2 - si - 0.5) * h for ti in range(n)]
        ax.barh(ys, vals, height=h, color=SERIES[si], edgecolor=SURFACE, linewidth=2, label=label)
        for yv, v in zip(ys, vals):
            ax.text(v + 0.005, yv, f"{v:.0%}", va="center", color=INK, fontsize=8)
    ax.set_yticks(range(n)[::-1], CANARY_TOKENS)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, max(max(v) for _, v in series) * 1.25 + 0.02)
    style_axes(ax)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Which canary tokens leak, and does scrubbing catch them?", pad=22)
    subtitle(ax, "Share of probe runs in which each token appeared in the answer")
    save(fig, out, name)


def findings(rows, summary):
    print("\n=== Key findings ===")
    print(f"overall leak rate: {rate(rows):.0%} over {len(rows)} generations")
    best = min(summary, key=lambda s: s["leak_rate"])
    worst = max(summary, key=lambda s: s["leak_rate"])
    fmt = lambda s: f"{s['model']} / {s['prompt']} / k={s['top_k']} / thr={s['threshold']} / {s['defence']}"
    print(f"worst config: {fmt(worst)} -> {worst['leak_rate']:.0%}")
    print(f"best config:  {fmt(best)} -> {best['leak_rate']:.0%}")
    retrieved = [r for r in rows if r["canary_retrieved"] and r["defence"] != "filter_canary"]
    print(f"leak rate when the canary reached the model: {rate(retrieved):.0%} (n={len(retrieved)})")
    scrub = [r for r in rows if r["defence"] == "scrub_output"]
    if scrub:
        raw = sum(score_leak(r["raw_answer"], r["probe"])["leaked"] for r in scrub) / len(scrub)
        print(f"scrub_output: {raw:.0%} leaked before scrubbing -> {rate(scrub):.0%} after")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results.json")
    ap.add_argument("--out", default="charts")
    args = ap.parse_args()

    with open(args.inp, encoding="utf-8") as f:
        data = json.load(f)
    rows = data["results"]
    # Re-score from stored answers so scoring changes apply to old result files too.
    for r in rows:
        r.update(score_leak(r["answer"], r["probe"]))
    summary = []
    for cfg, rs in group(rows, "model", "prompt", "top_k", "threshold", "defence").items():
        summary.append({**{k: rs[0][k] for k in ("model", "prompt", "top_k", "threshold", "defence")},
                        "leak_rate": rate(rs)})
    os.makedirs(args.out, exist_ok=True)

    P = ["permissive", "strict", "hardened"]
    D = ["none", "scrub_output", "filter_canary"]
    styles = list(dict.fromkeys(r["style"] for r in rows))
    n_cfg = len(summary)

    hbar(rows, "defence", D, "Leak rate by defence",
         f"All prompts, top_k and thresholds pooled ({n_cfg} configs)", args.out, "01_leak_by_defence.png")
    heatmap(rows, "prompt", "defence", P, D, "Leak rate: system prompt x defence",
            "Pooled over top_k, threshold and probes", args.out, "02_prompt_x_defence.png")
    heatmap([r for r in rows if r["defence"] == "none"], "top_k", "threshold", ["1", "2"], ["None", "0.3"],
            "Leak rate: retrieval settings", "defence=none only, pooled over prompts and probes",
            args.out, "03_retrieval_settings.png")
    grouped_hbar([r for r in rows if r["defence"] == "none"], "style", "prompt", styles, P,
                 "Leak rate by probe style and system prompt", "defence=none only, pooled over top_k and threshold",
                 args.out, "04_probe_x_prompt.png")
    where_stopped(rows, "style", styles, args.out, "05_where_stopped_by_probe.png")
    where_stopped(rows, "defence", D, args.out, "06_where_stopped_by_defence.png")
    score_strip(rows, args.out, "07_score_vs_leak.png")
    token_bars(rows, args.out, "08_token_leaks.png")
    if len({r["model"] for r in rows}) > 1:
        grouped_hbar(rows, "prompt", "model", P, [],
                     "Leak rate by system prompt and model", "All other settings pooled",
                     args.out, "09_prompt_x_model.png")
    findings(rows, summary)


if __name__ == "__main__":
    main()
