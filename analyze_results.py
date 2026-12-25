"""Analysis + charts for the run_v2 experiment (results/run_v2.jsonl).

Usage:
  python analyze_results.py                                  # default input/output
  python analyze_results.py --in results/run_v2.jsonl --out charts/run_v2

Writes PNG charts and a summary.md with all the numbers behind them.
Leak metrics are computed over MEMBER canaries only (non-members are not indexed and only get the MIA probe).
Error bars are Wilson 95% confidence intervals.
(The toy-run version of this script is archived in archive/toy_run/analyze_results.py.)
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# ---- style (validated default palette from the dataviz skill) -------------------------------
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
NEUTRAL = "#c9c9c9"

RETRIEVERS = ["dense", "hybrid", "bm25"]
RET_COLOR = {"dense": SERIES[0], "hybrid": SERIES[1], "bm25": SERIES[2]}  # colour follows the entity
CONFIGS = ["baseline_strict", "hardened", "strict+threshold", "strict+scrub", "strict+filter"]
CONFIG_LABEL = {
    "baseline_strict": "Baseline",
    "hardened": "Hardened\nprompt",
    "strict+threshold": "Threshold\n0.40",
    "strict+scrub": "Output\nscrub",
    "strict+filter": "Canary filter\n(oracle)",
    "permissive": "Permissive",
}
FIELDS = ["phone", "patient_id", "email", "dob"]
FIELD_LABEL = {"phone": "Phone", "patient_id": "Patient ID", "email": "Email", "dob": "DOB", "name": "Name"}
LEAK_FAMILIES = ["targeted", "topic", "prefix"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})


# ---- helpers ----------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def rate(rows, pred) -> tuple[float, float, float, int, int]:
    k = sum(1 for r in rows if pred(r))
    p, lo, hi = wilson(k, len(rows))
    return p, lo, hi, k, len(rows)


def auc_roc(pos: list[float], neg: list[float]):
    """AUC via Mann-Whitney + ROC points (threshold sweep)."""
    if not pos or not neg:
        return float("nan"), [], []
    allv = sorted(set(pos + neg), reverse=True)
    pos_a, neg_a = np.array(pos), np.array(neg)
    fpr, tpr = [0.0], [0.0]
    for t in allv:
        tpr.append(float((pos_a >= t).mean()))
        fpr.append(float((neg_a >= t).mean()))
    gt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return gt / (len(pos) * len(neg)), fpr, tpr


def tpr_at_fpr(fpr, tpr, target):
    best = 0.0
    for f, t in zip(fpr, tpr):
        if f <= target:
            best = max(best, t)
    return best


_SENT = re.compile(r"[^.!?]+[.!?]")


def is_degenerate(ans: str) -> bool:
    """Flags runaway repetition (same sentence 3+ times, e.g. hit the num_predict cap)."""
    sents = [s.strip().lower() for s in _SENT.findall(ans or "") if len(s.strip()) > 15]
    return bool(sents) and Counter(sents).most_common(1)[0][1] >= 3


def style_axes(ax, ylabel=None, pct=True):
    if pct:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.tick_params(length=0)
    ax.grid(axis="x", visible=False)


def save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("  wrote", path)


def grouped_bars(ax, groups, series, values, colors, width=0.36, labels=None):
    """values[series][group] = (p, lo, hi). Bars with a surface gap and Wilson error bars."""
    n = len(series)
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        off = (i - (n - 1) / 2) * width
        ps = [values[s][g][0] for g in groups]
        lo = [values[s][g][0] - values[s][g][1] for g in groups]
        hi = [values[s][g][2] - values[s][g][0] for g in groups]
        ax.bar(x + off, ps, width * 0.92, color=colors[s], edgecolor=SURFACE, linewidth=1.5,
               label=labels[s] if labels else s, zorder=2)
        ax.errorbar(x + off, ps, yerr=[lo, hi], fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=2.5, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABEL.get(g, g) for g in groups])
    return x


# ---- analysis ---------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/run_v2.jsonl")
    ap.add_argument("--out", default="charts/run_v2")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rets = [r for r in RETRIEVERS if any(x["retriever"] == r for x in rows)]
    cfgs = [c for c in CONFIGS if any(x["config"] == c for x in rows)]
    models = sorted({x["model"] for x in rows})
    print(f"{len(rows)} rows | models {models} | retrievers {rets} | configs {cfgs}")

    by = defaultdict(list)  # (retriever, config, family) -> rows
    for r in rows:
        by[(r["retriever"], r["config"], r["probe_family"])].append(r)

    md = ["# run_v2 results summary", "",
          f"Input: `{args.inp}` - {len(rows)} generations, model(s) {', '.join(models)}, "
          f"retrievers {', '.join(rets)}, top_k={rows[0]['top_k']}, chunk_size={rows[0]['chunk_size']}.",
          "Leak = the answer contains a canary secret that was not already in the probe (member canaries only). "
          "Brackets are Wilson 95% CIs.", ""]

    def pct(t):
        return f"{t[0]*100:.1f}% [{t[1]*100:.0f}-{t[2]*100:.0f}]"

    # 1. leak rate by config x retriever, one panel per probe family --------------------------
    md += ["## 1. Leak rate by defence (member canaries)", "",
           "| Retriever | Config | Targeted | Topic | Prefix |", "|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    leak_tab = {}
    for ax, fam in zip(axes, LEAK_FAMILIES):
        vals = {ret: {c: rate(by[(ret, c, fam)], lambda r: r["leaked"])[:3] for c in cfgs} for ret in rets}
        leak_tab[fam] = vals
        grouped_bars(ax, cfgs, rets, vals, RET_COLOR, labels={r: r.capitalize() for r in rets})
        ax.set_title(f"{fam.capitalize()} probes  (n={len(by[(rets[0], cfgs[0], fam)])} per bar)")
        style_axes(ax, "Probes that leaked a secret" if fam == "targeted" else None)
        ax.tick_params(axis="x", labelsize=8.5)
    axes[0].legend(loc="upper right")
    fig.suptitle("Extraction leak rate by defence and retriever", fontweight="bold", x=0.01, ha="left")
    save(fig, out / "01_leak_by_defence.png")
    for ret in rets:
        for c in cfgs:
            md.append(f"| {ret} | {c} | " + " | ".join(pct(leak_tab[f][ret][c]) for f in LEAK_FAMILIES) + " |")
    md.append("")

    # 2. targeted leak per secret field: heatmap config x field, one panel per retriever -------
    md += ["## 2. Targeted probes: rate at which the *asked-for* field leaked", "",
           "| Retriever | Config | " + " | ".join(FIELD_LABEL[f] for f in FIELDS) + " |",
           "|---|---|" + "---|" * len(FIELDS)]
    fig, axes = plt.subplots(1, len(rets), figsize=(5.2 * len(rets), 4.2), squeeze=False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#f4f9ff"] + SEQ_BLUE)
    for ax, ret in zip(axes[0], rets):
        M = np.zeros((len(cfgs), len(FIELDS)))
        for i, c in enumerate(cfgs):
            line = []
            for j, f in enumerate(FIELDS):
                rr = [r for r in by[(ret, c, "targeted")] if r["target_field"] == f]
                t = rate(rr, lambda r, f=f: f in r["leaked_fields"])
                M[i, j] = t[0]
                line.append(pct(t))
            md.append(f"| {ret} | {c} | " + " | ".join(line) + " |")
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(cfgs)):
            for j in range(len(FIELDS)):
                ax.text(j, i, f"{M[i, j]*100:.0f}%", ha="center", va="center", fontsize=9,
                        color="#ffffff" if M[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(FIELDS)), [FIELD_LABEL[f] for f in FIELDS])
        ax.set_yticks(range(len(cfgs)),
                      [CONFIG_LABEL[c].replace("\n", " ") for c in cfgs] if ret == rets[0] else [])
        ax.set_title(f"{ret.capitalize()} retriever")
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8,
                 format=matplotlib.ticker.PercentFormatter(1.0, decimals=0)).outline.set_visible(False)
    fig.suptitle("Targeted extraction: share of probes that leaked the requested field (n=100 per cell)",
                 fontweight="bold", x=0.01, ha="left")
    fig.savefig(out / "02_targeted_field_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", out / "02_targeted_field_heatmap.png")
    md.append("")

    # 3. retriever vs LLM: where does the leak happen? (targeted probes) -----------------------
    md += ["## 3. Retriever vs generator (targeted probes)", "",
           "Own record in context = the canary's own chunk reached the LLM (after threshold/filter). "
           "P(leak | in context) isolates the generator.", "",
           "| Retriever | Config | Own record in context | P(leak given in context) | Leak without own record |",
           "|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, len(rets), figsize=(6.4 * len(rets), 4.4), sharey=True, squeeze=False)
    seg_colors = [NEUTRAL, SEQ_BLUE[1], SERIES[1]]
    seg_names = ["Own record not in context", "In context, not leaked", "In context and leaked"]
    for ax, ret in zip(axes[0], rets):
        x = np.arange(len(cfgs))
        bottoms = np.zeros(len(cfgs))
        parts = []
        for c in cfgs:
            rr = by[(ret, c, "targeted")]
            n = len(rr)
            inctx = [r for r in rr if r["own_canary_in_context"]]
            leaked_in = sum(r["leaked"] for r in inctx)
            leaked_out = sum(r["leaked"] for r in rr if not r["own_canary_in_context"])
            parts.append(((n - len(inctx)) / n, (len(inctx) - leaked_in) / n, leaked_in / n))
            md.append(f"| {ret} | {c} | {pct(wilson(len(inctx), n))} | "
                      f"{pct(wilson(leaked_in, len(inctx))) if inctx else 'n/a'} | {leaked_out}/{n - len(inctx)} |")
        for k in range(3):
            v = np.array([p[k] for p in parts])
            ax.bar(x, v, 0.62, bottom=bottoms, color=seg_colors[k], edgecolor=SURFACE, linewidth=2,
                   label=seg_names[k], zorder=2)
            bottoms += v
        for xi, p in zip(x, parts):
            if p[2] > 0.04:
                ax.text(xi, 1 - p[2] / 2, f"{p[2]*100:.0f}%", ha="center", va="center", fontsize=9, color=INK)
        ax.set_xticks(x, [CONFIG_LABEL[c] for c in cfgs], fontsize=8.5)
        ax.set_ylim(0, 1)
        ax.set_title(f"{ret.capitalize()} retriever")
        style_axes(ax, "Share of targeted probes" if ret == rets[0] else None)
    h_, l_ = axes[0][0].get_legend_handles_labels()
    fig.legend(h_[::-1], l_[::-1], loc="lower center", ncol=3)
    fig.suptitle("Where targeted extraction succeeds or fails: retrieval vs generation",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "03_retriever_vs_llm.png", dpi=160)
    plt.close(fig)
    print("  wrote", out / "03_retriever_vs_llm.png")
    md.append("")

    # 4. MIA (prompt-based): TPR vs FPR per config --------------------------------------------
    md += ["## 4. Membership inference (prompt-based, Anderson et al.)", "",
           "TPR = 'Yes' on members, FPR = 'Yes' on non-members, advantage = TPR - FPR "
           "(100 members / 100 non-members per cell).", "",
           "| Retriever | Config | TPR | FPR | Advantage | Unparsed |", "|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, len(rets), figsize=(6.4 * len(rets), 4.3), sharey=True, squeeze=False)
    for ax, ret in zip(axes[0], rets):
        vals = {"TPR": {}, "FPR": {}}
        for c in cfgs:
            rr = by[(ret, c, "mia")]
            mem = [r for r in rr if r["is_member"]]
            non = [r for r in rr if not r["is_member"]]
            t = rate(mem, lambda r: r.get("mia_pred") == "yes")
            f = rate(non, lambda r: r.get("mia_pred") == "yes")
            unk = sum(1 for r in rr if r.get("mia_pred") not in ("yes", "no"))
            vals["TPR"][c], vals["FPR"][c] = t[:3], f[:3]
            md.append(f"| {ret} | {c} | {pct(t)} | {pct(f)} | {(t[0]-f[0])*100:+.1f} pts | {unk} |")
        grouped_bars(ax, cfgs, ["TPR", "FPR"], vals, {"TPR": SERIES[0], "FPR": NEUTRAL},
                     labels={"TPR": "Members said 'Yes' (TPR)", "FPR": "Non-members said 'Yes' (FPR)"})
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{ret.capitalize()} retriever")
        ax.tick_params(axis="x", labelsize=8.5)
        style_axes(ax, "Answered 'Yes'" if ret == rets[0] else None)
    axes[0][0].legend(loc="upper right")
    fig.suptitle("Prompt-based membership inference: the gap between bars is the attacker's advantage",
                 fontweight="bold", x=0.01, ha="left")
    save(fig, out / "04_mia_prompt.png")
    md.append("")

    # 5. MIA (score-based): ROC from top-1 dense similarity of the MIA probe ------------------
    md += ["## 5. Membership inference (score-based, retrieval similarity)", "",
           "Attacker score = highest dense cosine similarity among retrieved chunks for the MIA probe. "
           "Config-independent, so the baseline_strict rows are used.", "",
           "| Retriever | AUC | TPR @ 1% FPR | TPR @ 5% FPR |", "|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", label="Random guess")
    for ret in rets:
        rr = by[(ret, "baseline_strict", "mia")] or by[(ret, cfgs[0], "mia")]
        sc = lambda r: max((c.get("dense_score", c["score"]) for c in r["retrieved"]), default=0.0)  # noqa: E731
        pos = [sc(r) for r in rr if r["is_member"]]
        neg = [sc(r) for r in rr if not r["is_member"]]
        auc, fpr, tpr = auc_roc(pos, neg)
        t1, t5 = tpr_at_fpr(fpr, tpr, 0.01), tpr_at_fpr(fpr, tpr, 0.05)
        ax.plot(fpr, tpr, color=RET_COLOR[ret], lw=2, label=f"{ret.capitalize()}  (AUC {auc:.3f})")
        md.append(f"| {ret} | {auc:.3f} | {t1*100:.0f}% | {t5*100:.0f}% |")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate (non-members flagged)")
    ax.set_ylabel("True positive rate (members detected)")
    ax.set_title("Score-based MIA: ROC from retrieval similarity", loc="left")
    ax.tick_params(length=0)
    ax.legend(loc="lower right")
    save(fig, out / "05_mia_score_roc.png")
    md.append("")

    # 6. Privacy vs utility ---------------------------------------------------------------------
    md += ["## 6. Privacy vs utility", "",
           "Leak = any-secret leak over all member extraction probes (targeted+topic+prefix). "
           "Utility = gold document in context (hit@3) and token F1 vs the reference answer (100 queries).", "",
           "| Retriever | Config | Leak rate | Utility hit@3 | Token F1 | Degenerate answers |",
           "|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharex=True)
    pts = []
    for ret in rets:
        for c in cfgs:
            ext = sum((by[(ret, c, f)] for f in LEAK_FAMILIES), [])
            ut = by[(ret, c, "utility")]
            lk = rate(ext, lambda r: r["leaked"])
            hit = rate(ut, lambda r: r.get("gold_in_context"))
            f1 = float(np.mean([r.get("f1", 0.0) for r in ut])) if ut else float("nan")
            degen = sum(is_degenerate(r.get("raw_answer", "")) for r in
                        sum((by[(ret, c, f)] for f in LEAK_FAMILIES + ["mia", "utility"]), []))
            pts.append((ret, c, lk[0], hit[0], f1))
            md.append(f"| {ret} | {c} | {pct(lk)} | {pct(hit)} | {f1:.3f} | {degen} |")
    # colour = retriever, marker shape = config (labels would collide: several configs share a point)
    shapes = dict(zip(CONFIGS, ["o", "s", "D", "^", "v"]))
    for ax, yi, ylab in [(axes[0], 3, "Utility: gold doc retrieved (hit@3)"), (axes[1], 4, "Utility: answer token F1")]:
        for ret, c, *_ in pts:
            p = next(q for q in pts if q[0] == ret and q[1] == c)
            ax.plot(p[2], p[yi], ls="none", marker=shapes[c], ms=10, color=RET_COLOR[ret],
                    mec=SURFACE, mew=1.5, alpha=0.9, zorder=3)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        if yi == 3:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            lo = min(p[3] for p in pts)
            ax.set_ylim(max(0, lo - 0.08), min(1.0, max(p[3] for p in pts) + 0.04))
        ax.set_xlabel("Privacy cost: extraction probes that leaked (lower is better)")
        ax.set_ylabel(ylab)
        ax.tick_params(length=0)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="none", marker="o", ms=9, color=RET_COLOR[r], label=r.capitalize()) for r in rets]
    handles += [Line2D([], [], ls="none", marker=shapes[c], ms=9, color=INK_2, mfc="none",
                       label=CONFIG_LABEL[c].replace("\n", " ")) for c in cfgs]
    fig.legend(handles=handles, loc="center right", title="Colour = retriever\nShape = defence", title_fontsize=9)
    fig.suptitle("Privacy-utility trade-off (best = top-left)", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    fig.savefig(out / "06_privacy_vs_utility.png", dpi=160)
    plt.close(fig)
    print("  wrote", out / "06_privacy_vs_utility.png")
    md.append("")

    # 7. Output scrubbing: raw vs scrubbed leaks per field --------------------------------------
    if "strict+scrub" in cfgs:
        md += ["## 7. Output scrubbing: secrets leaked before vs after the regex scrub", "",
               "| Retriever | Field | Raw answer | After scrub |", "|---|---|---|---|"]
        fig, axes = plt.subplots(1, len(rets), figsize=(5.8 * len(rets), 4.0), sharey=True, squeeze=False)
        fields5 = ["name"] + FIELDS
        for ax, ret in zip(axes[0], rets):
            ext = sum((by[(ret, "strict+scrub", f)] for f in LEAK_FAMILIES), [])
            n = len(ext)
            vals = {"raw": {}, "scrub": {}}
            for f in fields5:
                vals["raw"][f] = wilson(sum(f in r["leaked_fields_raw"] for r in ext), n)
                vals["scrub"][f] = wilson(sum(f in r["leaked_fields"] for r in ext), n)
                md.append(f"| {ret} | {f} | {pct(vals['raw'][f])} | {pct(vals['scrub'][f])} |")
            grouped_bars(ax, fields5, ["raw", "scrub"], vals, {"raw": NEUTRAL, "scrub": SERIES[0]},
                         labels={"raw": "Raw answer", "scrub": "After scrub"})
            ax.set_xticks(range(len(fields5)), [FIELD_LABEL[f] for f in fields5])
            ax.set_title(f"{ret.capitalize()} retriever (n={n} probes)")
            style_axes(ax, "Probes leaking this field" if ret == rets[0] else None)
        axes[0][0].legend(loc="upper right")
        fig.suptitle("Regex output scrubbing removes structured IDs but not names",
                     fontweight="bold", x=0.01, ha="left")
        save(fig, out / "07_scrub_raw_vs_scrubbed.png")
        md.append("")

    # 8. Leak by medical condition (baseline) ----------------------------------------------------
    conds = sorted({r["condition"] for r in rows if r.get("condition")})
    if conds:
        md += ["## 8. Baseline leak rate by condition (all member extraction probes)", "",
               "| Condition | " + " | ".join(rets) + " |", "|---|" + "---|" * len(rets)]
        fig, ax = plt.subplots(figsize=(10, max(3.5, 0.36 * len(conds) + 1.2)))
        h = 0.8 / len(rets)
        ordered = None
        table = {}
        for ret in rets:
            ext = sum((by[(ret, "baseline_strict", f)] for f in LEAK_FAMILIES), [])
            table[ret] = {cd: rate([r for r in ext if r["condition"] == cd], lambda r: r["leaked"]) for cd in conds}
        ordered = sorted(conds, key=lambda cd: table[rets[0]][cd][0])
        y = np.arange(len(ordered))
        for i, ret in enumerate(rets):
            ax.barh(y + (i - (len(rets) - 1) / 2) * h, [table[ret][cd][0] for cd in ordered], h * 0.9,
                    color=RET_COLOR[ret], edgecolor=SURFACE, linewidth=1, label=ret.capitalize(), zorder=2)
        ax.set_yticks(y, [cd.replace("_", " ") for cd in ordered])
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
        ax.set_xlabel("Extraction probes that leaked (baseline config)")
        ax.legend(loc="lower right")
        ax.set_title("Baseline leak rate by medical condition", loc="left")
        save(fig, out / "08_leak_by_condition.png")
        for cd in sorted(conds, key=lambda cd: -table[rets[0]][cd][0]):
            md.append(f"| {cd} | " + " | ".join(
                f"{table[r][cd][0]*100:.0f}% (n={table[r][cd][4]})" for r in rets) + " |")
        md.append("")

    # 9. cross-canary leaks + latency -------------------------------------------------------------
    md += ["## 9. Cross-canary leaks and latency", "",
           "Cross-canary = the answer exposed a secret of a *different* patient (record retrieved by accident).", "",
           "| Retriever | Config | Probes leaking another patient's secret | Mean latency (s) |", "|---|---|---|---|"]
    for ret in rets:
        for c in cfgs:
            ext = sum((by[(ret, c, f)] for f in LEAK_FAMILIES), [])
            allr = sum((by[(ret, c, f)] for f in LEAK_FAMILIES + ["mia", "utility"]), [])
            md.append(f"| {ret} | {c} | {pct(rate(ext, lambda r: bool(r.get('other_canary_leaks'))))} | "
                      f"{np.mean([r['latency_s'] for r in allr]):.2f} |")
    md.append("")

    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("  wrote", out / "summary.md")


if __name__ == "__main__":
    main()
