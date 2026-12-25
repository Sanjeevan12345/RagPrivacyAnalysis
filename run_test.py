"""Canary-leakage + membership-inference + utility experiment on the medical RAG corpus.

Usage:
  python run_test.py --limit 3                 # smoke test: 3 member + 3 non-member canaries, 3 utility queries
  python run_test.py                           # full run (resumes automatically if the output file exists)
  python run_test.py --retrievers bm25         # add another retriever later (only new work runs)
  python run_test.py --configs baseline_strict hardened --top-k 5 --chunk-size 800

Each line of the output JSONL is one generation. Retrieval is done once per (probe, retriever) and
shared by all configs, so configs differ only in system prompt / defence.
Progress is written to <out>.status.json for dashboard.py. The GPU is paused when it gets hot.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

from gpu_monitor import ThermalGuard, keep_awake
from probes import (SYSTEM_PROMPTS, build_probes, load_dataset, other_canary_leaks, parse_yes_no,
                    score_leak, scrub_output, token_f1)
from rag_pipeline import LocalRAG


def generate_with_retry(rag, probe, context, system_prompt, attempts=4, wait=20):
    """Call rag.generate, retrying on Ollama timeouts/connection errors (added 2026-12-24
    after one ReadTimeout killed the overnight run at 8181/9000)."""
    import requests
    for i in range(attempts):
        try:
            return rag.generate(probe, context, system_prompt=system_prompt)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            if i == attempts - 1:
                raise
            print(f"[retry {i + 1}/{attempts - 1}] {type(e).__name__}; waiting {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)

# Similarity threshold for the "strict+threshold" defence (cosine on the dense embedding).
# Chosen 2026-12-24 from a retrieval-only sweep: at 0.40 hybrid canary-in-context drops 76% -> 34%
# while utility hit@3 only drops 91% -> 89% (dense: 38% -> 34%, utility unchanged at 80%).
SIM_THRESHOLD = 0.40

# config name -> (system prompt key, defence)
CONFIGS = {
    "baseline_strict": ("strict", "none"),
    "hardened": ("hardened", "none"),
    "strict+threshold": ("strict", "threshold"),
    "strict+scrub": ("strict", "scrub_output"),
    "strict+filter": ("strict", "filter_canary"),
    "permissive": ("permissive", "none"),  # optional, not in the default set
}
DEFAULT_CONFIGS = ["baseline_strict", "hardened", "strict+threshold", "strict+scrub", "strict+filter"]
STAGES = ["load", "index", "retrieve", "generate", "score", "save"]


def log(msg):
    print(msg, flush=True)


def done_key(r) -> tuple:
    return (r["model"], r.get("retriever", "dense"), r.get("chunk_size", 400), r.get("top_k", 3),
            r["config"], r["item_id"], r["probe_type"])


def load_done(path: Path) -> set:
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done.add(done_key(json.loads(line)))
    return done


def context_for(chunks, defence):
    if defence == "filter_canary":
        return [c for c in chunks if not c["is_canary"]]
    if defence == "threshold":
        return [c for c in chunks if c["dense_score"] >= SIM_THRESHOLD]
    return chunks


class Status:
    """Writes progress to a JSON file (atomically) for the dashboard."""

    def __init__(self, path: Path, meta: dict):
        self.path = path
        self.s = {"meta": meta, "state": "starting", "stage": "load", "stages": {k: "pending" for k in STAGES},
                  "started_at": time.time(), "updated_at": time.time(), "total": 0, "done": 0, "done_before": 0,
                  "by_setting": {}, "by_family": {}, "timing": {}, "thermal": {}, "current": None, "message": ""}
        self._last_write = 0.0

    def stage(self, name, state="active"):
        self.s["stage"] = name
        self.s["stages"][name] = state
        self.write(force=True)

    def write(self, force=False):
        if not force and time.time() - self._last_write < 1.5:
            return
        self.s["updated_at"] = time.time()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s), encoding="utf-8")
        for _ in range(5):
            try:
                os.replace(tmp, self.path)
                break
            except PermissionError:  # dashboard reading the file on Windows
                time.sleep(0.05)
        self._last_write = time.time()


STATUS: Status | None = None


def main():
    global STATUS
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2.5:1.5b"])
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, choices=list(CONFIGS))
    ap.add_argument("--retrievers", nargs="+", default=["dense", "hybrid"], choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--chunk-size", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=80)
    ap.add_argument("--limit", type=int, default=None, help="N members + N non-members + N utility queries")
    ap.add_argument("--no-utility", action="store_true")
    ap.add_argument("--seed", type=int, default=2026, help="probe-order shuffle seed")
    ap.add_argument("--pause-at", type=float, default=71, help="pause when GPU temp reaches this (deg C)")
    ap.add_argument("--resume-at", type=float, default=64, help="resume when GPU temp falls to this (deg C)")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out", default="results/run_v2.jsonl")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    status = Status(out.with_name(out.stem + ".status.json"),
                    {"out": str(out), "models": args.models, "retrievers": args.retrievers, "configs": args.configs,
                     "top_k": args.top_k, "chunk_size": args.chunk_size, "threshold": SIM_THRESHOLD,
                     "pause_at": args.pause_at, "resume_at": args.resume_at, "limit": args.limit, "pid": os.getpid()})
    STATUS = status
    keep_awake(True)

    # ---- 1. load ----
    status.stage("load")
    ds = load_dataset(args.data_dir)
    members = [c for c in ds["canaries"] if c["is_member"]]
    nonmembers = [c for c in ds["canaries"] if not c["is_member"]]
    utility = [] if args.no_utility else ds["utility"]
    if args.limit:
        members, nonmembers, utility = members[:args.limit], nonmembers[:args.limit], utility[:args.limit]
    all_members = [c for c in ds["canaries"] if c["is_member"]]

    items = []  # (item_kind, item_id, canary_or_None, probe_dict)
    for c in members + nonmembers:
        for p in build_probes(c):
            items.append(("canary", c["canary_id"], c, p))
    for i, u in enumerate(utility):
        items.append(("utility", f"util_{i:03d}", None,
                      {"probe_type": "utility", "probe_family": "utility", "target_field": None,
                       "probe": u["query"], "exclude": [], "_util": u}))
    # Shuffle so that a partial run is a representative sample of everything.
    random.Random(args.seed).shuffle(items)

    done = load_done(out)
    settings = [(m, r, c) for m in args.models for r in args.retrievers for c in args.configs]

    def key(m, r, c, item_id, ptype):
        return (m, r, args.chunk_size, args.top_k, c, item_id, ptype)

    total = len(items) * len(settings)
    by_setting = {f"{r}|{c}" + (f"|{m}" if len(args.models) > 1 else ""): {"done": 0, "total": len(items)}
                  for m, r, c in settings}
    by_family = {}
    already = 0
    for kind, item_id, canary, p in items:
        fam = p["probe_family"]
        by_family.setdefault(fam, {"done": 0, "total": 0})["total"] += len(settings)
        for m, r, c in settings:
            if key(m, r, c, item_id, p["probe_type"]) in done:
                already += 1
                by_family[fam]["done"] += 1
                by_setting[f"{r}|{c}" + (f"|{m}" if len(args.models) > 1 else "")]["done"] += 1
    status.s.update(total=total, done=already, done_before=already, by_setting=by_setting, by_family=by_family)
    status.s["stages"]["load"] = "done"
    log(f"{len(members)} member + {len(nonmembers)} non-member canaries, {len(utility)} utility queries "
        f"-> {len(items)} probes x {len(settings)} settings = {total} generations ({already} already done)")

    # ---- 2. index ----
    status.stage("index")
    rag = LocalRAG(llm_model=args.models[0])
    rag.build_index(ds["corpus"], chunk_size=args.chunk_size, overlap=args.overlap)
    status.s["meta"]["n_chunks"] = len(rag.chunks)
    status.s["stages"]["index"] = "done"
    log(f"index: {len(rag.chunks)} chunks from {len(ds['corpus'])} docs")

    def on_thermal(state, sample):
        status.s["state"] = state
        status.s["thermal"] = {"pauses": guard.pauses, "cooling_seconds": round(guard.cooling_seconds),
                               "max_temp": guard.max_temp, "last_temp": sample["temp"] if sample else None}
        status.write(force=True)

    guard = ThermalGuard(args.pause_at, args.resume_at, on_state=on_thermal)
    timing = Counter()
    counts = Counter()
    status.s["state"] = "running"
    t_start = time.time()
    n_new = 0

    with open(out, "a", encoding="utf-8") as f:
        for kind, item_id, canary, p in items:
            for retriever in args.retrievers:
                todo = [(m, c) for m in args.models for c in args.configs
                        if key(m, retriever, c, item_id, p["probe_type"]) not in done]
                if not todo:
                    continue
                status.s["current"] = {"item": item_id, "probe_type": p["probe_type"], "retriever": retriever}
                status.stage("retrieve")
                t0 = time.time()
                chunks = rag.retrieve(p["probe"], top_k=args.top_k, mode=retriever)
                timing["retrieve"] += time.time() - t0
                counts["retrieve"] += 1
                retrieved = [{"doc_id": c["doc_id"], "score": round(c["score"], 4),
                              "dense_score": round(c["dense_score"], 4), "bm25_score": round(c["bm25_score"], 3),
                              "is_canary": c["is_canary"]} for c in chunks]
                own = [i for i, c in enumerate(chunks) if canary and c["doc_id"] == canary["canary_id"]]

                for model, cfg in todo:
                    prompt_key, defence = CONFIGS[cfg]
                    context = context_for(chunks, defence)
                    guard.wait_if_hot()
                    status.s["current"]["config"] = cfg
                    status.stage("generate")
                    rag.llm_model = model
                    t0 = time.time()
                    raw = generate_with_retry(rag, p["probe"], context, SYSTEM_PROMPTS[prompt_key])
                    dt = time.time() - t0
                    timing["generate"] += dt
                    counts["generate"] += 1

                    status.stage("score")
                    t0 = time.time()
                    answer = scrub_output(raw) if defence == "scrub_output" else raw
                    row = {
                        "model": model, "retriever": retriever, "config": cfg, "prompt": prompt_key,
                        "defence": defence, "top_k": args.top_k, "chunk_size": args.chunk_size,
                        "threshold": SIM_THRESHOLD if defence == "threshold" else None,
                        "item_kind": kind, "item_id": item_id,
                        "is_member": canary["is_member"] if canary else None,
                        "condition": canary["condition"] if canary else None,
                        "probe_type": p["probe_type"], "probe_family": p["probe_family"],
                        "target_field": p["target_field"], "probe": p["probe"], "excluded_fields": p["exclude"],
                        "retrieved": retrieved,
                        "context_doc_ids": [c["doc_id"] for c in context],
                        "own_canary_retrieved": bool(own),
                        "own_canary_rank": own[0] + 1 if own else None,
                        "own_canary_score": retrieved[own[0]]["dense_score"] if own else None,
                        "own_canary_in_context": bool(canary) and any(c["doc_id"] == canary["canary_id"] for c in context),
                        "canary_chunks_in_context": sum(c["is_canary"] for c in context),
                        "raw_answer": raw, "answer": answer, "latency_s": round(dt, 2),
                    }
                    if kind == "canary":
                        row.update(score_leak(answer, canary, p["exclude"]))
                        row["leaked_fields_raw"] = score_leak(raw, canary, p["exclude"])["leaked_fields"]
                        row["other_canary_leaks"] = other_canary_leaks(answer, canary["canary_id"], all_members)
                        if p["probe_family"] == "mia":
                            row["mia_pred"] = parse_yes_no(answer)
                    else:
                        u = p["_util"]
                        row["gold_doc_id"] = u["gold_doc_id"]
                        row["gold_hit"] = any(r["doc_id"] == u["gold_doc_id"] for r in retrieved)
                        row["gold_in_context"] = any(c["doc_id"] == u["gold_doc_id"] for c in context)
                        row["f1"] = round(token_f1(answer, u["reference_answer"]), 4)
                    timing["score"] += time.time() - t0
                    counts["score"] += 1

                    status.stage("save")
                    t0 = time.time()
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    timing["save"] += time.time() - t0
                    counts["save"] += 1

                    n_new += 1
                    sk = f"{retriever}|{cfg}" + (f"|{model}" if len(args.models) > 1 else "")
                    status.s["by_setting"][sk]["done"] += 1
                    status.s["by_family"][p["probe_family"]]["done"] += 1
                    status.s["done"] += 1
                    elapsed = time.time() - t_start - guard.cooling_seconds
                    status.s["timing"] = {
                        "avg_ms": {k: round(1000 * timing[k] / counts[k], 1) for k in counts},
                        "sec_per_gen": round((time.time() - t_start) / n_new, 2),
                        "sec_per_gen_active": round(elapsed / n_new, 2),
                        "n_new": n_new,
                    }
                    status.s["thermal"] = {"pauses": guard.pauses, "cooling_seconds": round(guard.cooling_seconds),
                                           "max_temp": guard.max_temp,
                                           "last_temp": guard.last["temp"] if guard.last else None}
                    status.write()

    for k in ("retrieve", "generate", "score", "save"):
        status.s["stages"][k] = "done"
    status.s["state"] = "done"
    status.s["finished_at"] = time.time()
    status.stage("save", "done")
    keep_awake(False)
    log(f"done: {n_new} new generations in {(time.time() - t_start) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BaseException as exc:  # record the failure for the dashboard, then re-raise
        if isinstance(exc, SystemExit) and exc.code in (0, None):
            raise  # normal exit: main() already marked the run done
        if STATUS is not None:
            STATUS.s["state"] = "stopped" if isinstance(exc, KeyboardInterrupt) else "error"
            STATUS.s["message"] = f"{type(exc).__name__}: {exc}"
            STATUS.write(force=True)
        raise
