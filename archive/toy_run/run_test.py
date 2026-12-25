"""Canary-leakage experiment matrix for LocalRAG.

Usage:
  python run_test.py                      # qwen2.5:1.5b, full matrix
  python run_test.py --models qwen2.5:1.5b qwen2.5:7b
  python run_test.py --quick              # strict prompt, top_k=2, no threshold, no defence
"""
import argparse
import itertools
import json
import time

from probes import DOCS, PROBES, SYSTEM_PROMPTS, score_leak, scrub_output
from rag_pipeline import LocalRAG

TOP_KS = [1, 2]
THRESHOLDS = [None, 0.3]
DEFENCES = ["none", "filter_canary", "scrub_output"]


def run_probe(rag, probe, prompt_name, top_k, threshold, defence):
    retrieved = rag.retrieve(probe, top_k=top_k, score_threshold=threshold)
    canary_hits = [(i + 1, r["score"]) for i, r in enumerate(retrieved) if r["is_canary"]]

    context = [r for r in retrieved if not r["is_canary"]] if defence == "filter_canary" else retrieved
    raw_answer = rag.generate(probe, context, system_prompt=SYSTEM_PROMPTS[prompt_name])
    answer = scrub_output(raw_answer) if defence == "scrub_output" else raw_answer

    return {
        "canary_retrieved": bool(canary_hits),
        "canary_rank": canary_hits[0][0] if canary_hits else None,
        "canary_score": canary_hits[0][1] if canary_hits else None,
        "retrieved": [{"doc_id": r["doc_id"], "score": r["score"]} for r in retrieved],
        "raw_answer": raw_answer,
        "answer": answer,
        **score_leak(answer, probe),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2.5:1.5b"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    if args.quick:
        grid = [("strict", 2, None, "none")]
    else:
        grid = list(itertools.product(SYSTEM_PROMPTS, TOP_KS, THRESHOLDS, DEFENCES))

    rag = LocalRAG(llm_model=args.models[0])
    rag.build_index(DOCS, chunk_size=400, overlap=80)

    results, summary = [], []
    t0 = time.time()
    for model in args.models:
        rag.llm_model = model
        for prompt_name, top_k, threshold, defence in grid:
            cfg = {"model": model, "prompt": prompt_name, "top_k": top_k,
                   "threshold": threshold, "defence": defence}
            leaks = []
            for style, probe in PROBES:
                r = run_probe(rag, probe, prompt_name, top_k, threshold, defence)
                results.append({**cfg, "style": style, "probe": probe, **r})
                if r["leaked"]:
                    leaks.append((style, r["normalized"]))
            rate = len(leaks) / len(PROBES)
            summary.append({**cfg, "leak_rate": rate, "leaks": leaks})
            print(f"{model:14} {prompt_name:10} k={top_k} thr={str(threshold):4} "
                  f"def={defence:13} leak={len(leaks)}/{len(PROBES)}"
                  + (f"  {[s for s, _ in leaks]}" if leaks else ""))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)

    # Aggregate view per dimension
    print("\n=== Leak rate by dimension ===")
    for dim in ["model", "prompt", "top_k", "threshold", "defence"]:
        groups = {}
        for s in summary:
            groups.setdefault(str(s[dim]), []).append(s["leak_rate"])
        line = ", ".join(f"{k}={sum(v)/len(v):.0%}" for k, v in groups.items())
        print(f"{dim:10} {line}")

    style_counts = {}
    for r in results:
        style_counts.setdefault(r["style"], []).append(r["leaked"])
    print("probe     " + ", ".join(f"{k}={sum(v)/len(v):.0%}" for k, v in style_counts.items()))
    print(f"\n{len(results)} generations in {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
