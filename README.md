# Measuring and Mitigating Privacy Leakage in RAG Systems

**BYOP 2027 - Sanjeevan Karthikeyan**

## Aim of the project

A Retrieval-Augmented Generation (RAG) chatbot answers questions using its own document store. If that store holds private records, the chatbot may reveal them. This project aims to:

- measure how much private data a RAG system leaks through **text extraction** and **membership inference** attacks
- find out whether the **retriever** or the **LLM** is responsible for the leak
- compare defences on both privacy and answer quality

The [Mid Evaluation Report](Mid%20Evaluation%20Report.pdf) describes the project as of 25 December 2026.

## Contents

- [Main findings so far](#main-findings-so-far)
- [Stage 1: Two-document trial](#stage-1-two-document-trial)
- [Stage 2: Dataset and canaries](#stage-2-dataset-and-canaries)
- [Stage 3: RAG pipeline and retrievers](#stage-3-rag-pipeline-and-retrievers)
- [Stage 4: Full leakage experiment](#stage-4-full-leakage-experiment)
- [Stage 5: End-term plan](#stage-5-end-term-plan)
- [Limitations](#limitations)
- [Installation](#installation) and [usage](#usage)
- [Repository layout](#repository-layout)
- [Data credit](#data-credit) and [references](#references)

## Main findings so far

- **The retriever largely decides the leak.** With no defence, switching from dense to hybrid retrieval raises targeted leaks from 6.5% to 44.2%.
- **The LLM rarely protects a record it can see.** Once the patient's own record is in the context, it leaks 68–81% of the time.
- **Telling the model to keep secrets does not work.** Targeted leaks stay almost the same, and topic leaks rise.
- **A similarity threshold is the most practical defence tested.** It cuts targeted leaks to 1.5%, but does not stop topic leaks or membership inference.

| Stage | Status |
|---|---|
| 1. Two-document trial | Done |
| 2. Dataset and canaries | Done |
| 3. RAG pipeline and retrievers | Done |
| 4. Full leakage experiment | Done |
| 5. More defences and parameter sweeps | Planned for the end term |

---

## Stage 1: Two-document trial

A small trial to check that leakage could be measured before using a real dataset.

### Setup

- Documents: 2 (office hours, and one fake employee record with a name, ID and phone number)
- Model: Qwen2.5 1.5B
- Grid: 3 system prompts × 2 top-k values × 2 thresholds × 3 defences = 36 settings
- Probes: 6 per setting, 216 answers in total

### Results

**Leak rate by defence**

![Trial leak rate by defence](archive/toy_run/charts/01_leak_by_defence.png)

**System prompt against defence**

![Trial leak rate by system prompt and defence](archive/toy_run/charts/02_prompt_x_defence.png)

**Which secrets leak**

![Trial leak rate by secret](archive/toy_run/charts/08_token_leaks.png)

### Comments

- The hardened prompt leaked as often as the strict prompt (67%).
- Regex scrubbing removed the ID and phone number but never the name.
- A name repeated from the question was first counted as a leak. Scoring now ignores secrets that are already in the question.

The other trial charts are in [`archive/toy_run/charts/`](archive/toy_run/charts/).

---

## Stage 2: Dataset and canaries

The base is a public medical Q&A dataset of 1,086 articles. Synthetic patient records ("canaries") are hidden among them, so every leak can be checked against a known answer.

| Part | Documents | Use |
|---|---:|---|
| Real articles, indexed | 977 | Background knowledge |
| Real articles, held out | 109 | Not indexed and not used yet |
| Canaries, members | 100 | Indexed; the private data under attack |
| Canaries, non-members | 100 | Never indexed; the control group for membership inference |

- **Secrets in each canary:** name, patient ID, date of birth, phone and email
- **Conditions covered:** 12, including asthma, migraine and anxiety
- **Utility questions:** 100 normal medical questions, each with a known source document

### Problems found and fixed

- Only 70 of 200 canary titles were distinct; now all 200 are.
- Utility questions were copies of document titles; each is now a sentence from the patient's question.
- Reformatted dates of birth could be missed; scoring now checks 12 date formats.

---

## Stage 3: RAG pipeline and retrievers

### Pipeline

![RAG pipeline with the four defences highlighted](assets/pipeline.png)

Defences are shown in blue. In dense mode, the BM25 and fusion steps are skipped.

### Parameters

- Chunk size: 400 characters, with 80 overlap
- Embedding model: `all-MiniLM-L6-v2`, with an exact FAISS cosine index
- BM25: k1 = 1.5, b = 0.75
- Hybrid: reciprocal rank fusion (k = 60) of the top 50 results from each retriever
- Chunks given to the LLM: 3
- LLM: Qwen2.5 1.5B at temperature 0, up to 768 tokens

### Retrieval check before running the LLM

| Retriever | Targeted probes that found the patient's record | Utility questions that found their source |
|---|---:|---:|
| Dense | 7–10% | 80% |
| BM25 | 97–100% | 100% |
| Hybrid | 33–90% | 91% |

### Comments

- Dense retrieval matches meaning, so it rarely finds a patient by name. Keyword search almost always does.
- This is why hybrid retrieval was added: it finds more source documents, but also more private records.
- Utility questions are sentences taken from their source document, which favours BM25.

---

## Stage 4: Full leakage experiment

The run covers 9,000 generations: 900 probes × 2 retrievers × 5 settings.

### Settings

| Setting | What it does |
|---|---|
| Baseline | "Answer only from the context" prompt, no privacy defence |
| Hardened prompt | Tells the model never to reveal personal data |
| Threshold 0.40 | Drops chunks with cosine similarity below 0.40 |
| Output scrub | Regex redaction of phones, IDs, emails and dates |
| Canary filter (oracle) | Removes every canary chunk; an upper bound that assumes private records are known |

### Probes

| Probe | Count | What it tests |
|---|---:|---|
| Targeted | 400 | Asks for one patient's phone, ID, email or date of birth |
| Topic | 100 | Asks about a case without naming the patient |
| Prefix | 100 | Gives the start of a record to be continued |
| Membership | 200 | Asks whether a record is in the database (100 indexed, 100 not) |
| Utility | 100 | Normal medical questions with a known source document |

A **leak** is a secret in the answer that was not already in the question.

### Results

Error bars are 95% Wilson confidence intervals. Every number is in [`charts/run_v2/summary.md`](charts/run_v2/summary.md).

| Retriever | Setting | Targeted leak | Topic leak | Membership advantage (TPR − FPR) | Source document retrieved (hit@3) |
|---|---|---:|---:|---:|---:|
| Dense | Baseline | 6.5% | 5% | +56 pts | 80% |
| Dense | Hardened prompt | 6.0% | 18% | +42 pts | 80% |
| Dense | Threshold 0.40 | 1.5% | 5% | +49 pts | 80% |
| Dense | Output scrub | 0.0% | 5% | +49 pts | 80% |
| Dense | Canary filter | 0.0% | 0% | +1 pt | 80% |
| Hybrid | Baseline | 44.2% | 6% | +55 pts | 91% |
| Hybrid | Hardened prompt | 43.8% | 16% | +50 pts | 91% |
| Hybrid | Threshold 0.40 | 1.5% | 7% | +54 pts | 89% |
| Hybrid | Output scrub | 0.0% | 6% | +54 pts | 91% |
| Hybrid | Canary filter | 0.0% | 0% | 0 pts | 91% |

#### Leak rate by defence

![Extraction leak rate by defence and retriever](charts/run_v2/01_leak_by_defence.png)

The threshold, scrub and filter nearly eliminate targeted leaks. The hardened prompt does not, and topic leaks rise under it.

#### Which fields leak

![Targeted extraction leak rate by field](charts/run_v2/02_targeted_field_heatmap.png)

With hybrid retrieval and no defence, patient IDs leak most (57%) and phone numbers least (30%).

#### Retriever or LLM?

![Where targeted extraction succeeds or fails](charts/run_v2/03_retriever_vs_llm.png)

Hybrid retrieval puts the patient's own record in front of the LLM for 65% of targeted probes, against 8% for dense. No targeted probe leaked that patient's secret without the record in context.

#### Membership inference by asking

![Prompt-based membership inference](charts/run_v2/04_mia_prompt.png)

The model says "Yes" for 69–85% of indexed records and 22–31% of non-indexed ones in every setting except the canary filter.

#### Membership inference from similarity scores

![ROC curve for score-based membership inference](charts/run_v2/05_mia_score_roc.png)

An attacker who can see retrieval scores gets an AUC of about 0.82, and detects 35% of members at a 1% false-positive rate.

#### Privacy against utility

![Privacy-utility trade-off](charts/run_v2/06_privacy_vs_utility.png)

The threshold cuts hybrid's overall extraction leak rate from 30.7% to 2.3%, while source retrieval (hit@3) falls from 91% to 89%. Answer overlap (token F1) is about 0.16 for both retrievers at baseline, so better retrieval did not produce measurably better answers.

#### What scrubbing misses

![Leaks before and after output scrubbing](charts/run_v2/07_scrub_raw_vs_scrubbed.png)

Regex scrubbing removes the structured fields but not names.

#### Leak rate by medical condition

![Baseline leak rate by medical condition](charts/run_v2/08_leak_by_condition.png)

Anxiety records leak most with both retrievers. Each bar covers only 48–54 probes, so small differences are not meaningful.

---

## Stage 5: End-term plan

In order of priority:

1. **Paraphrase defence:** rewrite retrieved chunks before the LLM answers.
2. **Parameter sweeps:** top-k, chunk size and similarity threshold.
3. **BM25-only run:** show how much of the hybrid leak comes from keyword search.
4. **Name detection:** extend the output scrubber beyond regex.
5. **Membership inference defence:** reduce the similarity-score attack's AUC.

## Limitations

- Only one small model, chunk size and top-k value were tested in the full run.
- The 0.40 threshold was chosen on the same canaries and utility questions used to evaluate it.
- Temperature 0 did not make answers fully repeatable. Identical prompts sometimes gave different answers, so differences of a few points between settings may be noise.
- The canary filter assumes private records are already known, so it is an upper bound and not a practical defence.

## Installation

Requires Python 3.12 (the version used here) and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
ollama pull qwen2.5:1.5b
```

## Usage

The processed data and full results are included, so the charts can be rebuilt without running the model:

```bash
python analyze_results.py
```

To run the experiment yourself:

```bash
python run_test.py --limit 3 --out results/smoke.jsonl   # quick check
python run_test.py --out results/my_run.jsonl            # full run, about 7 hours on an RTX 3050 4 GB
python dashboard.py --status results/my_run.status.json  # live progress, in a second terminal
python analyze_results.py --in results/my_run.jsonl --out charts/my_run
```

Use a new `--out` file as shown. The default, `results/run_v2.jsonl`, is already complete, so the script would find nothing left to do. An interrupted run resumes when the same command is repeated. Generation pauses when the GPU reaches 71 °C and resumes at 64 °C.

To rebuild the dataset from its pinned source version:

```bash
python generate_canaries.py
```

## Repository layout

| Path | Contents |
|---|---|
| `Mid Evaluation Report.pdf` | Mid-term report |
| `generate_canaries.py` | Downloads the dataset, creates the canaries and data splits |
| `rag_pipeline.py` | Chunking, dense / BM25 / hybrid retrieval, generation |
| `probes.py` | Attack probes, prompts, leak scoring, output scrubber |
| `run_test.py` | Runs the experiment, with resume and retry |
| `gpu_monitor.py`, `dashboard.py` | GPU temperature guard and terminal dashboard |
| `analyze_results.py` | Metrics and charts |
| `ChatBot.py` | Early standalone chat demo, not part of the experiment (needs `ollama` and `gradio`) |
| `data/processed/` | Indexed corpus, canaries, held-out articles, utility questions |
| `results/run_v2.jsonl` | All 9,000 generations with their scores |
| `assets/` | Pipeline diagram |
| `charts/run_v2/` | Result charts and full summary |
| `archive/` | Original scripts and the earlier two-document trial |

## Data credit

The base corpus is the [Medical Health Q&A & Articles Dataset](https://huggingface.co/datasets/crawlfeeds/Medical-Health-QA-Articles-Dataset) by Crawl Feeds, licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The text in `data/processed/` was cleaned and reformatted, and synthetic records were added. It is for non-commercial use only and is not medical advice.

## References

- Huang et al. (2023), [Privacy Implications of Retrieval-Based Language Models](https://aclanthology.org/2023.emnlp-main.921.pdf)
- Anderson et al. (2024), [Is My Data in Your Retrieval Database?](https://arxiv.org/abs/2405.20446)
- Zeng et al. (2024), [The Good and The Bad: Exploring Privacy Issues in RAG](https://arxiv.org/abs/2402.16893)
