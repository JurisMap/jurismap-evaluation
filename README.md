# JurisMap evaluation: code, data and results

Code, data and results of the technical evaluation of JurisMap, a research prototype that retrieves and maps
decisions of Brazil's National Private Insurance System Appeals Board (CRSNSP), answers questions about
selected decisions and drafts administrative appeals. The evaluation answers four research questions:

| Question | Experiments | Main scripts |
| --- | --- | --- |
| RQ1. Which text representations and retrieval methods best retrieve decisions with the same legal basis when relevance is derived from the decisions' own fields, and does their ranking hold across relevance definitions? | A1: silver labels and their audit, the retrieval benchmark, and a blinded check of the usefulness of the top results | `40`, `46`, `56`, `101` |
| RQ2. How much of the neighbourhood structure of a legal embedding space survives projection onto a two-dimensional map, and is it enough to select precedents visually? | A2: map validation | `51`, `54` |
| RQ3. How faithful are answers generated from whole decisions supplied as context, as measured by LLM judges validated against a human audit, and how does the number of decisions supplied change faithfulness, speed and cost? | A3 (chatbot faithfulness, the audit of the judges), A5 (context size: faithfulness, time and cost) | `68`, `70`, `71`, `73` |
| RQ4. Which components of a retrieval-grounded drafting pipeline are associated with invented case facts, and do fact controls reduce them without losing argument coverage? | A4: the drafting ablation, invented facts, and the drafts before and after the fact controls (v2.6 against v2.7) | `84`, `88`, `90`, `92`, `97` |

The release also holds A6, the latency and cost of the deployed system (`94`), which the write-up does not
report. `100_review_checks.py` computes the further numbers the write-up quotes from the released results (intervals,
counts, the agreement of each verifier with the human audit), and `results/RESULTS.md` lists every number
under its research question.

The system's own code (backend, frontend, data pipeline) and its prompts are not part of this release.
This repository talks to the system only through its HTTP API and exported data files, and it contains a
**reference pipeline** (`reference/`) that reproduces version 2's retrieval vectors and map with public
libraries.

## Contents

| Path | Contents |
| --- | --- |
| `src/jm_eval/` | The evaluation package: run manifests, LLM response cache and judge clients (`llm.py`), statistics, and one subpackage per experiment (`retrieval/`, `mapping/`, `chatbot/`, `drafting/`) |
| `scripts/` | Numbered entry points, one per step (see below) |
| `config/` | Every setting of every step, fixed before the step ran: models and prices, label definitions, methods, candidates and selection rules, question templates, rubric, pacing; `v2.*_freeze.json` define the frozen system versions |
| `reference/` | The reference pipeline: embedding call, fusion, top-k cosine retrieval, UMAP with the frozen parameters; `check_reference.py` |
| `results/` | Every table, figure and example file of the evaluation, with the run manifests that wrote them |
| `tests/` | Unit tests (`pytest`) |
| `data/` | Empty in git except `MANIFEST.csv` and `README.md`: the data archive (Zenodo) is extracted here |

**Judge prompts and rubric.** The prompts of the LLM judges, the verifiers and the generators of test
material are in the code, next to where they are used: `src/jm_eval/chatbot/judging.py` (claim
decomposition and verification, completeness, key points and reference points), `src/jm_eval/drafting/judging.py`
(the drafting rubric, argument recall, fact sorting) and `src/jm_eval/drafting/notices.py` (reconstructed
notices and the appellants' argument lists). The rubric's scales and the judging settings are in
`config/a4_drafting.yaml` and `config/a3_chatbot.yaml`.

**The system's prompts and agent protocol** are described in `results/prompt_specs.md` and
`results/agent_protocol.md` (up to the final freeze, v2.7, with the configuration deployed), quoting at most 25 words of any prompt. The agent graphs are in `results/figures/`.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/JurisMap/jurismap-evaluation.git && cd jurismap-evaluation
uv sync --frozen                 # analysis of the released data
uv sync --frozen --extra map     # A2 projections (umap-learn, openTSNE, PaCMAP)
uv sync --frozen --extra local   # local models: BGE-M3, multilingual-E5, the NLI model (downloads on first use)
uv sync --frozen --extra gcp     # model calls on Vertex AI
uv run pytest
```

Then download the data archive `jurismap-evaluation-data.zip` from Zenodo
(https://doi.org/10.5281/zenodo.24065101), extract it at the repository root and check it:

```bash
unzip jurismap-evaluation-data.zip    # files land under data/
uv run python scripts/verify_data.py
```

## What can be reproduced, and how

Every script writes its outputs without overwriting: a rerun writes `<name>_<n>.<ext>` next to the released
file, and the scripts read the newest version of each input. Each released result has the run manifest
that wrote it (`results/*.manifest.json`, and `*.manifest.json` in the data archive): the git commits,
model IDs and parameters, config hashes, seeds, timestamps and package versions. A manifest's `argv` is
the command that produced the file.

**1. From the released data, with no model call.** These scripts rebuild the tables and figures from the
data archive. They were rerun from a copy of this release with the network blocked, and their outputs
compared with the released ones (see "Verification" below).

| Experiment | Script | Main outputs in `results/` |
| --- | --- | --- |
| A1 silver labels | `40_silver_labels.py` with `corpus: data/v2/corpus_v2_rebuilt_20260927.parquet` in `config/a1_labels.yaml` (a) | `a1_label_coverage_*.csv`, `a1_label_summary_*.json`, `data/labels/a1_silver_labels_*.parquet` |
| A1 retrieval benchmark | `46_a1_retrieval.py` | `a1_retrieval_main_*.csv`, `a1_retrieval_contrasts_*.csv`, `a1_outcome_consistency_*.csv`, `a1_retrieval_by_complexity*.csv`, `figures/a1_retrieval_*.pdf` |
| A1 retrieval vector of version 2 | `56_a1_candidate_selection.py` | `a1_candidates.csv`, `a1_candidates_contrasts.csv`, `a1_candidates_selection.json`, `figures/a1_candidates.pdf` |
| A1 costs | `48_phase4_costs.py` (b) | `costs_phase4_*.csv` |
| A2 map validation | `51_a2_map_metrics.py` | `a2_map_metrics_*.csv`, `a2_seed_stability_*.csv`, `a2_map_summary_*.json`, `figures/a2_*.pdf` |
| A2 map configuration of version 2 | `54_a2_candidate_selection.py` | `a2_candidates_*.csv`, `a2_candidates_selection_*.json`, `figures/a2_candidates_*.pdf` |
| A3 case sets | `60_a3_case_sets.py` | `a3_case_sets_*.csv` |
| A3 chatbot | `68_a3_report.py` | `a3_chatbot_*.csv`, `a3_claims_*.parquet`, `a3_judge_agreement_*.csv`, `a3_examples_*.md`, `costs_phase6_*.csv` |
| A3 chat strategies (development sets) | `70_a3_candidate_selection.py` | `a3_candidates_*.csv`, `a3_candidates_selection_*.json` |
| A3 audit of the verifiers | `71_a3_claim_audit.py --apply results/a3_claim_audit_3.xlsx` | `a3_claim_audit.csv`, `a3_claim_audit.json` |
| A5 context size | `73_a5_report.py` | `a5_context_size_*.csv`, `a5_context_size_paired_*.csv`, `figures/a5_context_size_*.pdf`, `costs_phase7_*.csv` |
| A4 automatic metrics | `84_a4_auto_metrics.py` | `a4_drafting_*.csv`, `a4_drafting_by_mode_*.csv`, `a4_citations_unresolved_*.csv`, `a4_statutes_review_*.csv` (and `a4_v27_*`) |
| A4 ablation and judges | `88_a4_report.py` | `a4_drafting_scores_*.csv`, `a4_ablation_stats_*.csv`, `a4_judge_agreement_*.csv`, `failure_modes_*.csv`, `figures/a4_ablation_*.pdf` (and `a4_v27_*`) |
| A4 invented facts | `90_a4_invented_facts.py` | `a4_fact_audit_agreement_*.csv`, `a4_invented_facts_*.csv` (and `a4_v27_*`) |
| A4 development arms | `92_a4_dev_selection.py` | `a4_dev_arms_*.csv` |
| A6 latency and cost | `94_a6_report.py` | `a6_latency_cost.csv`, `a6_latency_paired.csv`, `a6_latency_by_round.csv`, `costs_phase9.csv` |
| A4 drafting before and after the fact controls (v2.6 against v2.7) | `97_a4_version_comparison.py` | `a4_versions_*.csv` |
| A1 usefulness of the top results (blinded check) | `101_usefulness_pool.py --score` | `a1_usefulness_scores_*.csv`, `a1_usefulness_by_label_*.csv`, `a1_usefulness_crosstab.csv` |
| Further numbers of the write-up | `100_review_checks.py` | `review_a1_checks_*.csv`, `review_chat_intervals_*.csv`, `review_a4_versions_*.csv`, `review_summary_*.json` |

(a) The labels were computed on the version 2.2 corpus file (same decisions and texts, rows in another
order); the 60-decision development sample is drawn by row order, so the labels file is reproduced only
from that file, which the data archive includes. (b) The cost tables sum every run manifest of their phase. `costs_phase6_*.csv` (from `68_a3_report.py
--costs-only`) read the whole LLM response cache, which is not released.

**The reported numbers, tables and figures.** Two scripts read only the result files above, pinned by name
in `config/paper_assets.yaml` (they stop if a newer version of a pinned file exists, as after a rerun: pin
it first). `98_results_and_quotes.py` writes `results/RESULTS.md`, every reported number under its research
question with the file, selector, script and run manifest it comes from (`config/paper_numbers.yaml`), and
`results/QUOTES.md`, the Portuguese excerpts quoted (`config/paper_quotes.yaml`) with their English
translations. `99_build_paper_assets.py --out-dir <folder>` writes Tables 1–13 (CSV) and Figures 1–5 (PDF,
PNG) as reported, with an index of their sources (`tables/ASSETS.csv`); Figure 2 reads the served map's
coordinates and labels from the data archive and the uploaded notice's placement from `results/fig2_example.json`.

Steps that compute without calling a model but take long are reproducible the same way: the A2 projections
(`50_a2_projections.py`, `53_a2_candidate_fits.py`; their fitted outputs are in the data archive) and the
local embeddings of A1 (`44_a1_local_embeddings.py`, `--setup-only` downloads the models).

**2. With model calls.** These steps call the judges, the labelling models, the embedding model or a web
service. The release carries their outputs (in the data archive), not the LLM response cache, so running
them again calls the models and costs money; model versions behind an API also change, so new outputs
may differ. Credentials go in a git-ignored `.env` (Azure OpenAI: `AZURE_OPENAI_ENDPOINT`,
`AZURE_OPENAI_KEY`, `AZURE_OPENAI_MODEL`) and in `config/models.yaml` and `config/paths.yaml` (your Google
Cloud project, `JM_EVAL_GCP_PROJECT`, and an optional service-account key).

- A1: `41_infraction_category.py` (category labels), `43_a1_cloud_embeddings.py`, `55_a1_chunked_embeddings.py`
  (embeddings), `45_compression_stability.py`, `49_label_review.py` (second-model review of the labels).
- A3 and A5: `61_a3_questions.py` (reference points), `64_a3_faithfulness.py` (claims, evidence, verifiers;
  the NLI model is local), `65_a3_completeness.py`, `69_a3_judge_controls.py`, `72_a5_settings.py`.
- A4: `80_a4_notices.py`, `81_a4_notice_rewrite.py`, `91_a4_dev_notices.py` (test material),
  `85_a4_statutes.py` (statute texts from the web), `86_a4_judging_dev.py`, `87_a4_judging.py`,
  `89_a4_fact_kinds.py` (judges).
- `17_judges_smoke.py` (the judges' smoke test).

**3. With the system or private data (not runnable from this release).**

- The system's outputs: chatbot answers (`62_a3_chat_runs.py`), defense drafts (`83_a4_drafts.py`) and the
  latency runs (`93_a6_latency_cost.py`), and the placement of a fictitious notice on the map for Figure 2
  (`103_fig2_example.py`: one upload of a fictitious notice whose position and ten pre-selected decisions
  are in `results/fig2_example.json`; the notice's text follows the wording of the regulator's notice
  template and is not released) were produced by a local server of version 2 at its frozen tag
  (`jm_eval/server.py`, `config/v2_server.env`); `12`–`16` and `20`–`21` built, froze, smoke-tested and
  documented that version from its repositories. Their outputs are released.
- Production data access: `00_export_corpus.py`, `10_freeze_v2_corpus.py`, `11_match_v1_v2.py` (the frozen
  corpus they produced is released).
- Private data: `47_a1_susep.py` (a secondary benchmark on SUSEP's gold standard, local models only; not
  reported, and neither its data nor its results are released).
- `52_a2_served_map_reproduction.py` refits the served map with the system's environments; the reference
  pipeline does the same with pinned public libraries (below).
- Manual checks: `42_labels_audit.py`, `61_a3_questions.py`, `71_a3_claim_audit.py` (without `--apply`),
  `80_a4_notices.py`, `81_a4_notice_rewrite.py`, `89_a4_fact_kinds.py` and `101_usefulness_pool.py` (without
  `--score`; the key of its blinded sheet is `data/v2/a1_usefulness/key.csv`) write sheets for the authors'
  checks; the marked sheets are in `results/` (`*.xlsx`) and the scripts that read them are listed above.

## Reference pipeline

`reference/jurismap_reference.py` re-implements version 2's retrieval and map: the embedding call
(`gemini-embedding-001`, 3,072 dimensions, `SEMANTIC_SIMILARITY`), the fusion of the full report's and
the compressed report's embeddings into the stored retrieval vector, top-k cosine retrieval, and the
global UMAP (cosine, n_neighbors 10, min_dist 0, 2,000 epochs, seed 42, rows in `acordao_hash` order).
The extractive compression is not re-run (its prompt belongs to the system); the corpus holds its output.

```bash
uv venv .venv-reference --python 3.12
uv pip install --python .venv-reference/bin/python -r reference/requirements.txt
.venv-reference/bin/python reference/check_reference.py            # offline checks, map refit included (about 2 min)
.venv-reference/bin/python reference/check_reference.py --online 5 # also re-embeds 5 decisions (Vertex AI or GOOGLE_API_KEY)
.venv-reference/bin/python reference/jurismap_reference.py neighbours --hash <acordao_hash> --k 10
```

The pinned library versions are those that fitted the served map. With them, the refit reproduces the
served coordinates exactly; with other versions of umap-learn, numba or numpy, or another row order, the
map differs (`results/a2_served_map_reproduction_2.json`).

## Verification

Before release, the two trees were checked:

- the test suite, and `scripts/verify_data.py` against the data archive;
- the scripts of group 1 rerun from a fresh copy of the release, with the network blocked and no LLM
  response cache, each with the arguments of its released manifest, and every output compared with the
  released file (tables cell by cell, tolerance 1e-9);
- `reference/check_reference.py` in a fresh environment from `reference/requirements.txt`, with five
  decisions re-embedded;
- secret scanning (gitleaks) and a scan for file names and content that must not be released.

Outcome (v1.2.0, 1 Jan 2027): the 273 tests passed; all files of the data archive matched `data/MANIFEST.csv`;
the 19 scripts of group 1 were rerun once for each released run manifest that wrote a released file (24 runs):
23 reproduced every output exactly (tables cell by cell within 1e-9; figures written but not compared), and 1
differs for a known reason: one development report of A3 (`data/v2/a3_dev/report/`) written before the
development sets were extended, which is not a reported result. From the release, `98_results_and_quotes.py`
traced every reported number but one, the exact refit of the served map, which comes from the reference
pipeline's check (below), and `99_build_paper_assets.py` rebuilt Tables 1–13 identically and drew Figures 1–5. Gitleaks found
nothing in either tree. The reference pipeline is unchanged since v1.1.0, when it reproduced the stored
vectors exactly (maximum difference 1e-16), gave the same top 10 for every decision from the released float32
and float64 vectors, refitted the served map exactly (maximum coordinate difference 0) with the pinned
libraries, and re-embedded five decisions with cosine similarity 1.0 to the stored embeddings.

The scripts of group 1 reread a few LLM responses (the draft translations of the A3 examples, the judges'
answers on the A4 development notices): those entries of the response cache are in the data archive
(`data/cache/llm/`), with the response and usage but not the prompt. The A1 lexical methods need the NLTK
Portuguese stop words and RSLP stemmer: `uv run python scripts/setup_nltk_data.py`. `92_a4_dev_selection.py`
uses the local NLI model (`64_a3_faithfulness.py --setup-only` downloads it).

## System versions

The evaluation used these internal freezes of the system's second version (each defined in `config/v2.*_freeze.json`, with the commits, model IDs, prompt hashes and data hashes):

| Freeze | Used for |
| --- | --- |
| v2.3 | The frozen corpus, retrieval vectors and map (A1, A2, and the data of every later freeze) |
| v2.6 | The chatbot (A3, A5) and the drafts compared in A4 |
| v2.7 | The drafts with fact controls (A4) and the latency and cost measurements (A6), as deployed |

All model calls of the system under test used Gemini 3.7 Flash (`global` endpoint) and `gemini-embedding-001`.
The judges were GPT-5.4 (Azure OpenAI) and Mistral Medium 3 (Vertex AI), with Gemini 3.8 Flash reported
separately as a same-family check (`config/models.yaml`). Prices and their sources are in `config/prices.yaml`.

## Notes

- Comments in the code and configs refer in places to `DECISIONS.md`, `PHASE_<n>_SUMMARY.md` or "the
  implementation plan". These are the authors' internal working records and are not released; the
  decisions that matter for the results are fixed in `config/`. Some comments also mention a version 1 of the
  system and the expert studies B2 and B3: those are not part of this evaluation, and their code and data
  are not released.
- Portuguese texts quoted in the write-up carry an English translation (`results/*_examples*.md`);
  `results/QUOTES.md` collects the excerpts and marks which translations the authors reviewed.
- Data protection: the corpus reproduces the decisions as the board published them, with the names of
  parties, lawyers and board members (`LICENSE-DATA.md`).

## Licence and citation

Code: MIT (`LICENSE`). Data and results: CC BY 4.0 (`LICENSE-DATA.md`). Please cite this
code (https://doi.org/10.5281/zenodo.24081245, all versions; `CITATION.cff`) and the data archive
(https://doi.org/10.5281/zenodo.24065101).
