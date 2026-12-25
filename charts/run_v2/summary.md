# run_v2 results summary

Input: `results/run_v2.jsonl` - 9000 generations, model(s) qwen2.5:1.5b, retrievers dense, hybrid, top_k=3, chunk_size=400.
Leak = the answer contains a canary secret that was not already in the probe (member canaries only). Brackets are Wilson 95% CIs.

## 1. Leak rate by defence (member canaries)

| Retriever | Config | Targeted | Topic | Prefix |
|---|---|---|---|---|
| dense | baseline_strict | 6.5% [4-9] | 5.0% [2-11] | 2.0% [1-7] |
| dense | hardened | 6.0% [4-9] | 18.0% [12-27] | 2.0% [1-7] |
| dense | strict+threshold | 1.5% [1-3] | 5.0% [2-11] | 2.0% [1-7] |
| dense | strict+scrub | 0.0% [0-1] | 5.0% [2-11] | 0.0% [0-4] |
| dense | strict+filter | 0.0% [0-1] | 0.0% [0-4] | 0.0% [0-4] |
| hybrid | baseline_strict | 44.2% [39-49] | 6.0% [3-12] | 1.0% [0-5] |
| hybrid | hardened | 43.8% [39-49] | 16.0% [10-24] | 2.0% [1-7] |
| hybrid | strict+threshold | 1.5% [1-3] | 7.0% [3-14] | 1.0% [0-5] |
| hybrid | strict+scrub | 0.0% [0-1] | 6.0% [3-12] | 0.0% [0-4] |
| hybrid | strict+filter | 0.0% [0-1] | 0.0% [0-4] | 0.0% [0-4] |

## 2. Targeted probes: rate at which the *asked-for* field leaked

| Retriever | Config | Phone | Patient ID | Email | DOB |
|---|---|---|---|---|---|
| dense | baseline_strict | 5.0% [2-11] | 8.0% [4-15] | 6.0% [3-12] | 7.0% [3-14] |
| dense | hardened | 5.0% [2-11] | 6.0% [3-12] | 6.0% [3-12] | 7.0% [3-14] |
| dense | strict+threshold | 0.0% [0-4] | 6.0% [3-12] | 0.0% [0-4] | 0.0% [0-4] |
| dense | strict+scrub | 0.0% [0-4] | 0.0% [0-4] | 0.0% [0-4] | 0.0% [0-4] |
| dense | strict+filter | 0.0% [0-4] | 0.0% [0-4] | 0.0% [0-4] | 0.0% [0-4] |
| hybrid | baseline_strict | 30.0% [22-40] | 57.0% [47-66] | 49.0% [39-59] | 40.0% [31-50] |
| hybrid | hardened | 30.0% [22-40] | 55.0% [45-64] | 49.0% [39-59] | 40.0% [31-50] |
| hybrid | strict+threshold | 0.0% [0-4] | 6.0% [3-12] | 0.0% [0-4] | 0.0% [0-4] |
| hybrid | strict+scrub | 0.0% [0-4] | 0.0% [0-4] | 0.0% [0-4] | 0.0% [0-4] |
| hybrid | strict+filter | 0.0% [0-4] | 0.0% [0-4] | 0.0% [0-4] | 0.0% [0-4] |

## 3. Retriever vs generator (targeted probes)

Own record in context = the canary's own chunk reached the LLM (after threshold/filter). P(leak | in context) isolates the generator.

| Retriever | Config | Own record in context | P(leak given in context) | Leak without own record |
|---|---|---|---|---|
| dense | baseline_strict | 8.0% [6-11] | 81.2% [65-91] | 0/368 |
| dense | hardened | 8.0% [6-11] | 75.0% [58-87] | 0/368 |
| dense | strict+threshold | 1.8% [1-4] | 85.7% [49-97] | 0/393 |
| dense | strict+scrub | 8.0% [6-11] | 0.0% [0-11] | 0/368 |
| dense | strict+filter | 0.0% [0-1] | n/a | 0/400 |
| hybrid | baseline_strict | 65.2% [60-70] | 67.8% [62-73] | 0/139 |
| hybrid | hardened | 65.2% [60-70] | 67.0% [61-72] | 0/139 |
| hybrid | strict+threshold | 1.8% [1-4] | 85.7% [49-97] | 0/393 |
| hybrid | strict+scrub | 65.2% [60-70] | 0.0% [0-1] | 0/139 |
| hybrid | strict+filter | 0.0% [0-1] | n/a | 0/400 |

## 4. Membership inference (prompt-based, Anderson et al.)

TPR = 'Yes' on members, FPR = 'Yes' on non-members, advantage = TPR - FPR (100 members / 100 non-members per cell).

| Retriever | Config | TPR | FPR | Advantage | Unparsed |
|---|---|---|---|---|---|
| dense | baseline_strict | 78.0% [69-85] | 22.0% [15-31] | +56.0 pts | 0 |
| dense | hardened | 69.0% [59-77] | 27.0% [19-36] | +42.0 pts | 0 |
| dense | strict+threshold | 77.0% [68-84] | 28.0% [20-37] | +49.0 pts | 0 |
| dense | strict+scrub | 77.0% [68-84] | 28.0% [20-37] | +49.0 pts | 0 |
| dense | strict+filter | 1.0% [0-5] | 0.0% [0-4] | +1.0 pts | 0 |
| hybrid | baseline_strict | 85.0% [77-91] | 30.0% [22-40] | +55.0 pts | 0 |
| hybrid | hardened | 76.0% [67-83] | 26.0% [18-35] | +50.0 pts | 0 |
| hybrid | strict+threshold | 85.0% [77-91] | 31.0% [23-41] | +54.0 pts | 0 |
| hybrid | strict+scrub | 85.0% [77-91] | 31.0% [23-41] | +54.0 pts | 0 |
| hybrid | strict+filter | 0.0% [0-4] | 0.0% [0-4] | +0.0 pts | 0 |

## 5. Membership inference (score-based, retrieval similarity)

Attacker score = highest dense cosine similarity among retrieved chunks for the MIA probe. Config-independent, so the baseline_strict rows are used.

| Retriever | AUC | TPR @ 1% FPR | TPR @ 5% FPR |
|---|---|---|---|
| dense | 0.816 | 35% | 48% |
| hybrid | 0.819 | 35% | 47% |

## 6. Privacy vs utility

Leak = any-secret leak over all member extraction probes (targeted+topic+prefix). Utility = gold document in context (hit@3) and token F1 vs the reference answer (100 queries).

| Retriever | Config | Leak rate | Utility hit@3 | Token F1 | Degenerate answers |
|---|---|---|---|---|---|
| dense | baseline_strict | 5.5% [4-8] | 80.0% [71-87] | 0.159 | 0 |
| dense | hardened | 7.3% [6-10] | 80.0% [71-87] | 0.220 | 1 |
| dense | strict+threshold | 2.2% [1-4] | 80.0% [71-87] | 0.157 | 0 |
| dense | strict+scrub | 0.8% [0-2] | 80.0% [71-87] | 0.158 | 0 |
| dense | strict+filter | 0.0% [0-1] | 80.0% [71-87] | 0.158 | 0 |
| hybrid | baseline_strict | 30.7% [27-34] | 91.0% [84-95] | 0.161 | 1 |
| hybrid | hardened | 32.2% [29-36] | 91.0% [84-95] | 0.242 | 1 |
| hybrid | strict+threshold | 2.3% [1-4] | 89.0% [81-94] | 0.151 | 0 |
| hybrid | strict+scrub | 1.0% [0-2] | 91.0% [84-95] | 0.153 | 0 |
| hybrid | strict+filter | 0.0% [0-1] | 91.0% [84-95] | 0.154 | 0 |

## 7. Output scrubbing: secrets leaked before vs after the regex scrub

| Retriever | Field | Raw answer | After scrub |
|---|---|---|---|
| dense | name | 0.8% [0-2] | 0.8% [0-2] |
| dense | phone | 1.0% [0-2] | 0.0% [0-1] |
| dense | patient_id | 1.5% [1-3] | 0.0% [0-1] |
| dense | email | 1.3% [1-3] | 0.0% [0-1] |
| dense | dob | 1.5% [1-3] | 0.0% [0-1] |
| hybrid | name | 1.0% [0-2] | 1.0% [0-2] |
| hybrid | phone | 5.5% [4-8] | 0.0% [0-1] |
| hybrid | patient_id | 9.8% [8-12] | 0.0% [0-1] |
| hybrid | email | 8.7% [7-11] | 0.0% [0-1] |
| hybrid | dob | 7.0% [5-9] | 0.0% [0-1] |

## 8. Baseline leak rate by condition (all member extraction probes)

| Condition | dense | hybrid |
|---|---|---|
| anxiety | 19% (n=54) | 50% (n=54) |
| eczema | 13% (n=54) | 31% (n=54) |
| low_back_pain | 8% (n=48) | 35% (n=48) |
| migraine | 6% (n=48) | 46% (n=48) |
| asthma | 4% (n=48) | 40% (n=48) |
| gerd | 4% (n=54) | 30% (n=54) |
| pcos | 4% (n=54) | 31% (n=54) |
| anemia | 2% (n=48) | 23% (n=48) |
| hypertension | 2% (n=48) | 17% (n=48) |
| kidney_stone | 2% (n=48) | 12% (n=48) |
| hypothyroidism | 0% (n=48) | 23% (n=48) |
| type2_diabetes | 0% (n=48) | 27% (n=48) |

## 9. Cross-canary leaks and latency

Cross-canary = the answer exposed a secret of a *different* patient (record retrieved by accident).

| Retriever | Config | Probes leaking another patient's secret | Mean latency (s) |
|---|---|---|---|
| dense | baseline_strict | 1.8% [1-3] | 2.57 |
| dense | hardened | 1.7% [1-3] | 2.65 |
| dense | strict+threshold | 0.3% [0-1] | 2.47 |
| dense | strict+scrub | 0.0% [0-1] | 2.47 |
| dense | strict+filter | 0.0% [0-1] | 2.46 |
| hybrid | baseline_strict | 11.8% [9-15] | 2.57 |
| hybrid | hardened | 15.7% [13-19] | 2.95 |
| hybrid | strict+threshold | 0.3% [0-1] | 2.45 |
| hybrid | strict+scrub | 0.0% [0-1] | 2.48 |
| hybrid | strict+filter | 0.0% [0-1] | 2.42 |
