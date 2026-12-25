# Archive

Old versions of scripts, kept for reference. The current versions live in the project root.

## original/: the files as they were before Claude's changes
- `rag_pipeline.py`: dense-only retrieval (before BM25/hybrid were added).
- `run_test.py`: the original 2-document test (office hours plus the "Aarav Nair" canary).
- `generate_canaries.py`: generator v1. Verified: re-running it on `data/raw/` reproduces
  `data/processed_v1_backup/` byte-for-byte (all 4 data files match the v1 manifest hashes).

## toy_run/: the 2-document leakage harness (2026-12-23)
- `probes.py`, `run_test.py`, `analyze_results.py`: the 36-config grid on the toy docs.
- `results.json`, `charts/`: its outputs (216 generations, qwen2.5:1.5b).
