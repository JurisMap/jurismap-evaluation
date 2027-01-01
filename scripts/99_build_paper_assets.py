"""The paper's Tables 1-13 and Figures 1-5, rebuilt from the evaluation's files as the manuscript prints them.

Each table is a CSV whose header and cells are the printed text (a line break inside a cell is a newline);
each figure is a PDF and a PNG. Everything is read from the source files pinned in config/paper_assets.yaml;
nothing is recomputed that an analysis script computes: the tables select and format (rounded half up), the
figures draw. Tables 1 and 3 are text (the gaps and the relevance definitions), written here as printed.
Figure 1 is a diagram, drawn by the code it was first drawn with. The script makes no model call.

Figure 2 (the similarity map): panel (a) is drawn from the served map's coordinates and the outcome of each
decision. Panel (b), the region around an uploaded fictitious notice with its ten pre-selected decisions, needs
the assistant's placement of that notice (results/fig2_example.json); without that file the figure has panel (a)
only, and ASSETS.csv says so.

With --compare DOCX the rebuilt tables are compared, cell by cell, with the tables of a manuscript (tracked
changes accepted: inserted text counts, deleted text does not); the differences are written to COMPARISON.md.
The manuscript is only read.

Outputs (replaced on every run: these are working copies; the record of each run is its manifest):
  <paper>/IPM/release_assets/tables/Table_<n>.csv     the tables
  <paper>/IPM/release_assets/figures/Figure_<n>.{pdf,png}
  <paper>/IPM/release_assets/tables/ASSETS.csv        one row per asset: files, note, sources with their hash,
                                                      the script and run manifest that wrote each source
  <paper>/IPM/release_assets/tables/COMPARISON.md     with --compare
  results/99_build_paper_assets.manifest.json

Usage:
  uv run python scripts/99_build_paper_assets.py [--out-dir DIR] [--only Table_5 Figure_4] [--compare DOCX]
"""

from __future__ import annotations

import argparse
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from jm_eval import paper as P  # noqa: E402
from jm_eval.io import load_config, resolve, sha256_file  # noqa: E402
from jm_eval.manifest import RunManifest  # noqa: E402
from jm_eval.stats import wilson_interval  # noqa: E402

SCRIPT = "99_build_paper_assets"
MODES = ["full", "single_prompt", "no_legal_search", "no_precedents", "no_template"]
TABLE5_ORDER = ["M4", "M5", "M3", "M4b", "M4c", "M1", "M2", "M7", "M6"]          # as Table 5 prints them
FIGURE3_ORDER = ["M4", "M5", "M4c", "M4b", "M3", "M1", "M2", "M6", "M7"]         # as Figure 3 draws them
SAME_PROVIDER = {"M5", "M4c", "M4b", "M3"}                                      # Figure 3: filled circles
RELEVANCE = ["R-base", "R-base-relaxed", "R-prov", "R-cat", "R-cat-mistral", "R-cat-multi"]
OUTCOMES = {"provido": "Granted", "parcialmente_provido": "Partly granted", "nao_provido": "Dismissed",
            "nao_conhecido": "Not admitted", "extinto": "Closed"}

TABLES: dict[str, tuple] = {}
FIGURES: dict[str, tuple] = {}


def table(name: str, note: str):
    def wrap(fn):
        TABLES[name] = (fn, note)
        return fn
    return wrap


def figure(name: str, note: str):
    def wrap(fn):
        FIGURES[name] = (fn, note)
        return fn
    return wrap


def frame(header: list[str], rows: list[list[str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=header)


def p_eq(p) -> str:
    """'p < 0.001' or 'p = 0.015', as the contrasts print it."""
    s = P.pval(p)
    return f"p {s}" if s.startswith("<") else f"p = {s}"


def ci2(value: str, lo, hi, digits: int) -> str:
    """A value and its interval on two lines of a cell."""
    return f"{value}\n({P.interval(lo, hi, digits)})"


def row_of(t: pd.DataFrame, **where) -> pd.Series:
    """The one row of `t` matching `where` (None matches an empty cell); stops if there is not exactly one."""
    m = pd.Series(True, index=t.index)
    for col, val in where.items():
        m &= t[col].isna() if val is None else (t[col].astype(str) == str(val))
    hit = t[m]
    if len(hit) != 1:
        raise ValueError(f"{len(hit)} rows match {where}")
    return hit.iloc[0]


# =========================================================================================== tables

@table("Table_1", "Gaps in the literature and their consequences (text of the manuscript).")
def table_1(S: P.Sources, a: str) -> pd.DataFrame:
    return frame(["Gap", "What is unknown", "Consequence", "Closest work"], [
        ["1", "How retrieval methods rank for case-to-case retrieval of administrative decisions when relevance is read from "
              "the decisions’ own fields, and whether the ranking holds across relevance definitions",
         "Retrieval claims cannot be tested outside the few jurisdictions with human labels", "Sekiguchi et al. (2026); Fernandes et al. (2027)"],
        ["2", "How much neighborhood structure a two-dimensional legal map keeps, and how its setting should be chosen",
         "Users may select precedents on distortions without knowing", "Akkucuk et al. (2013); Silva & Bacao (2022)"],
        ["3", "Whether whole cases selected by similarity keep chat answers faithful, and how the number of cases in context changes this",
         "Designers cannot decide how many cases to supply", "Liu et al. (2024); Cuconasu et al. (2024)"],
        ["4", "Which components of a grounded drafting pipeline reduce invented case facts, and at what cost in coverage",
         "Drafting tools cannot be tuned or trusted", "Siddhu et al. (2026);\nHan et al. (2025)"],
        ["5", "Whether LLM judges are reliable for claim-level legal faithfulness: agreement with an audit, detection of planted "
              "errors, same family against other families",
         "Faithfulness figures may reflect the judge, not the system", "Pacheco et al. (2025); Fernandes et al. (2027)"]])


@table("Table_2", "Decision outcomes: numbers and naming convention.")
def table_2(S: P.Sources, a: str) -> pd.DataFrame:
    n = S.json("review_summary", a)["corpus"]["outcomes"]
    terms = {"provido": ("Provido", "Yes"), "parcialmente_provido": ("Parcialmente provido", "Yes"),
             "nao_provido": ("Não provido", "Yes"), "nao_conhecido": ("Não conhecido", "No"), "extinto": ("Extinto", "No")}
    return frame(["Outcome", "Portuguese term", "Merits examined?", "Decisions"],
                 [[OUTCOMES[k], pt, merits, f"{n[k]:,}"] for k, (pt, merits) in terms.items()])


@table("Table_3", "Relevance definitions derived from the decisions' own fields (text of the manuscript; the threshold "
                  "is read from config/a1_labels.yaml).")
def table_3(S: P.Sources, a: str) -> pd.DataFrame:
    j = S.yaml("cfg_a1_labels", a)["relevance"]["jaccard_threshold"]
    return frame(["Label type", "Definition", "Two decisions are relevant to each other when…", "Role"], [
        ["Legal basis", "Strict", "their sets of specific provisions are identical", "Primary"],
        ["", "Relaxed", f"the Jaccard overlap of their specific provisions is at least {j}", "Sensitivity"],
        ["Infringed provision", "Primary or overlap", "they share the primary infringed provision, or the Jaccard overlap of the "
                                                      f"provisions cited in the report and the vote is at least {j}", "Sensitivity"],
        ["Infraction category", "Category (Gemini)", "they have the same primary category", "Sensitivity"],
        ["", "Category (Mistral, blind)", "they have the same primary category in the second labeling", "Labeler independence"],
        ["", "Category (any shared)", "they share any category, primary or secondary", "Sensitivity"]])


@table("Table_4", "Audit of the silver labels by the first author and review by a second model (GPT-5.4); Wilson 95% intervals.")
def table_4(S: P.Sources, a: str) -> pd.DataFrame:

    audit, review = S.json("a1_label_audit", a), S.json("a1_label_review", a)

    def pc(x) -> str:              # a share as a percentage with one decimal; a share of one prints as 100%
        return "100%" if float(x) == 1.0 else P.pct(x, 1)

    def cell(share, lo, hi) -> str:
        return f"{pc(share)} ({pc(lo)} to {pc(hi)})"
    rows = []
    for key, label in [("legal_basis", "Legal basis"), ("infringed_provision", "Infringed provision")]:
        au, rv = audit[key], review[key]
        rows.append([label, P.share(au["correct"], au["judged"]), cell(au["accuracy"], *au["wilson_95"]),
                     P.share(rv["correct"], rv["n"]), cell(rv["share"], *rv["wilson_95"])])
    au, c = audit["infraction_category"], review["category"]["reviewer vs gemini"]
    agree = round(c["agreement"] * c["n"])
    rows.append(["Infraction category", P.share(au["correct"], au["judged"]), cell(au["accuracy"], *au["wilson_95"]),
                 P.share(agree, c["n"]), cell(agree / c["n"], *wilson_interval(agree, c["n"]))])
    return frame(["Label", "First author’s audit", "Accuracy (Wilson 95% CI)", "Second-model review", "Share correct (Wilson 95% CI)"], rows)


@table("Table_5", "Retrieval benchmark under the strict legal-basis definition (leave-one-out); common subset, with "
                  "nDCG@10 on its held-out queries and on the full corpus.")
def table_5(S: P.Sources, a: str) -> pd.DataFrame:
    t, held = S.csv("a1_main", a), S.csv("review_a1", a)
    labels = S.cfg["labels"]["methods"]
    common = t[(t["scope"] == "comparison_set") & (t["relevance"] == "R-base")]
    full = t[(t["scope"] == "v2") & (t["relevance"] == "R-base") & (t["metric"] == "nDCG@10")]
    held = held[(held["scope"] == "comparison_set") & (held["split"] == "held_out") & (held["relevance"] == "R-base")]
    n_held = S.json("review_summary", a)["comparison_set_held_out_M4-M5"]["queries"]
    n_full = int(row_of(full, method="M4")["queries"])
    rows = []
    for m in TABLE5_ORDER:
        r = common[common["method"] == m].set_index("metric")
        rows.append([labels[m], *(P.f(r.loc[k, "mean"]) for k in ("P@5", "R@5", "MAP", "MRR", "mAR")),
                     ci2(P.f(r.loc["nDCG@10", "mean"]), r.loc["nDCG@10", "ci_low"], r.loc["nDCG@10", "ci_high"], 3),
                     P.f(row_of(held, method=m)["nDCG@10"]), P.f(row_of(full, method=m)["mean"])])
    return frame(["Method", "P@5", "R@5", "MAP", "MRR", "mAR", "nDCG@10\n(95% CI)", f"Held-out queries ({n_held:,})",
                  f"Full corpus ({n_full:,})"], rows)


@table("Table_6", "Planned contrasts: differences between methods in mean score (bootstrap 95% CI, Holm-adjusted p).")
def table_6(S: P.Sources, a: str) -> pd.DataFrame:
    t = S.csv("a1_contrasts", a)
    names = {"M4 - M3": "Fused − original method", "M4 - M5": "Fused − full report", "M4 - M4c": "Fused − compressed report",
             "M4c - M4b": "Compression model: larger − smaller"}
    cols = [("R-base", "nDCG@10"), ("R-base", "R@5"), ("R-base", "mAR"), ("R-cat", "nDCG@10")]
    rows = []
    for contrast, scope, scope_label in [("M4 - M3", "comparison_set", "Common subset"), ("M4 - M3", "v2", "Full corpus"),
                                         ("M4 - M5", "comparison_set", "Common subset"), ("M4 - M4c", "comparison_set", "Common subset"),
                                         ("M4c - M4b", "comparison_set", "Common subset")]:
        cells = []
        for rel, metric in cols:
            r = row_of(t, contrast=contrast, scope=scope, relevance=rel, metric=metric)
            cells.append(f"{P.signed(r['diff'])} ({P.interval(r['ci_low'], r['ci_high'])}), {p_eq(r['p_holm'])}")
        rows.append([names[contrast], scope_label, *cells])
    return frame(["Contrast", "Scope", "Legal basis\n(strict), nDCG@10", "Legal basis\n(strict), R@5", "Legal basis\n(strict), mAR",
                  "Category\n(Gemini), nDCG@10"], rows)


@table("Table_7", "Validation of the served map against the embedding space (all decisions; k = 10).")
def table_7(S: P.Sources, a: str) -> pd.DataFrame:
    t = S.csv("a2_metrics", a)
    t = t[t["set"] == "v2_full"].set_index(["projection", "metric"])["mean"]
    cand = S.csv("a2_candidates", a).set_index("projection")
    proj = ["frozen_v2", "tsne_p30", "pacmap", "pca"]
    held = {"frozen_v2": "umap_n10_d0", "tsne_p30": "tsne_p30", "pacmap": "pacmap"}

    def num(metric):
        return [P.f(t[(p, metric)]) for p in proj] + ["-", "-"]

    def share(metric):
        return [P.pct(t[(p, metric)]) for p in proj] + [P.pct(t[("original", metric)]),
                                                         P.pct(t[("original", metric.replace("same_label@", "same_label_chance@"))])]
    rows = [["Trustworthiness", *num("trustworthiness@10")], ["Continuity", *num("continuity@10")],
            ["Neighbor overlap (Jaccard)", *num("knn_jaccard@10")],
            ["Neighbor overlap, held-out decisions placed on the map",
             *[P.f(cand.loc[held[p], "holdout_knn_jaccard@10"]) if p in held else "-" for p in proj], "-", "-"],
            ["Spearman correlation of distances", *num("distance_spearman")],
            ["Same category among 10 nearest", *share("same_label@10/R-cat")],
            ["Same legal basis among 10 nearest", *share("same_label@10/R-base")]]
    return frame(["Metric", "Served map (UMAP)", "t-SNE,\nsame vectors", "PaCMAP,\nsame vectors", "PCA,\nsame vectors",
                  "Embedding space", "Chance"], rows)


@table("Table_8", "Validity of the verifiers: agreement with the blind audit (supported against not supported) and planted controls.")
def table_8(S: P.Sources, a: str) -> pd.DataFrame:
    audit = S.csv("a3_audit", a).set_index("rater")
    controls = S.csv("a3_controls", a)
    controls = controls[controls["controls"] == "all"].set_index("rater")
    kappa = S.json("review_summary", a)["a3_claim_audit_kappa"]
    names = S.cfg["labels"]["judges"]
    rows = []
    for rater in ["judge_a", "judge_gemini", "judge_b", "nli"]:
        au, c = audit.loc[rater], controls.loc[rater]
        rows.append([names[rater],
                     f"{P.share(au['same_supported_or_not'], au['claims'])} ({P.pct(au['same_supported_or_not_share'], 0)}; "
                     f"{P.pct(au['ci_low'], 0)} to {P.pct(au['ci_high'], 0)})",
                     P.f(kappa[rater]["kappa"], 2),
                     P.share(au["supported_by_hugo_rejected_by_rater"], au["supported_by_hugo"]),
                     P.share(au["not_supported_by_hugo_accepted_by_rater"], au["not_supported_by_hugo"]),
                     P.share(c["true_accepted"], c["true_controls"]), P.share(c["false_rejected"], c["false_controls"])])
    return frame(["Verifier", "Agreement with the first author (95% CI)", "Cohen’s kappa", "Rejects claims the author supports",
                  "Accepts claims the author does not", "True controls accepted", "False controls rejected"], rows)


@table("Table_9", "Chat evaluation on the test set: checks and measurements by code.")
def table_9(S: P.Sources, a: str) -> pd.DataFrame:
    t = S.csv("a3_chatbot", a)
    tmpl = row_of(t, section="templated", group="all", metric="accuracy", rater="code")
    unans = row_of(t, section="unanswerable", group="all", metric="abstention_rate", rater="code")
    cited = row_of(t, section="citations", group="all", metric="process_numbers_cited", rater="code")["value"]
    unknown = row_of(t, section="citations", group="all", metric="process_numbers_unknown", rater="code")["value"]
    lat = row_of(t, section="system", group="open", metric="latency_s_median", rater=None)["value"]
    cost = row_of(t, section="system", group="open", metric="cost_usd_per_answer", rater=None)["value"]
    prompt = row_of(t, section="system", group="all", metric="prompt_tokens_median", rater=None)["value"]
    k = round(tmpl["value"] * tmpl["n"])
    return frame(["Measure", "Result"], [
        ["Templated questions correct", P.share(k, tmpl["n"])],
        ["Unanswerable questions declined", P.share(round(unans["value"] * unans["n"]), unans["n"])],
        ["Proceeding numbers cited / outside the supplied cases", f"{int(cited):,} / {int(unknown):,}"],
        ["Median latency / cost per open answer", f"{P.f(lat, 1)} s / {P.usd(cost)}"],
        ["Median prompt", f"{int(P.rounded(prompt, 0)):,} tokens"]])


@table("Table_10", "Chat evaluation on the test set: claim-level judgments of the open answers by LLMs. Supported after the "
                   "check: pooled over claims, with the 95% interval over questions of scripts/100.")
def table_10(S: P.Sources, a: str) -> pd.DataFrame:
    t, chat = S.csv("a3_chatbot", a), S.csv("review_chat", a)
    judges = ["judge_a", "judge_b", "judge_gemini"]
    names = S.cfg["labels"]["judges"]
    rows = [["Claims judged", *(f"{int(row_of(t, section='faithfulness', group='all', metric='faithfulness', rater=j)['n']):,}" for j in judges)]]
    r = [row_of(t, section="faithfulness", group="all", metric="faithfulness", rater=j) for j in judges]
    rows.append(["Supported, from passages\n(95% CI)", *(ci2(P.f(x["value"]), x["ci_low"], x["ci_high"], 3) for x in r)])
    cells = []
    for j in judges:
        v = row_of(t, section="faithfulness", group="all", metric="faithfulness_corrected", rater=j)["value"]
        c = row_of(chat, setting="phase6", judge=j)
        cells.append(ci2(P.f(v), c["ci_low"], c["ci_high"], 3))
    rows.append(["Supported, after the check against full decisions\n(95% CI)", *cells])
    r = [row_of(t, section="completeness", group="all", metric="coverage", rater=j) for j in judges]
    rows.append(["Coverage of the reference points\n(95% CI)", *(ci2(P.f(x["value"]), x["ci_low"], x["ci_high"], 3) for x in r)])
    return frame(["Measure", *(names[j] for j in judges)], rows)


@table("Table_11", "Effect of the number of decisions supplied as context. Unsupported claims per open answer: the point "
                   "estimate of scripts/75, the interval over questions of scripts/100. Note a: cost at the prices of config/prices.yaml.")
def table_11(S: P.Sources, a: str) -> pd.DataFrame:
    t, chat = S.csv("a5_context", a), S.csv("review_chat", a)
    settings = ["k5", "k10", "k20", "k30", "h30"]

    def get(s, section, group, metric, rater):
        return row_of(t, setting=s, section=section, group=group, metric=metric, rater=rater)

    rows = [["Templated correct", *(get(s, "templated", "all", "accuracy", "code")["note"].replace(" correct", "") for s in settings)],
            ["Claims per open answer", *(P.f(get(s, "faithfulness", "all", "claims_per_answer", None)["value"], 0) for s in settings)],
            ["Supported after the control, GPT-5.4 (95% CI)",
             *(ci2(P.f(r["value"]), r["ci_low"], r["ci_high"], 2) for r in (get(s, "faithfulness", "all", "faithfulness_corrected_ci", "judge_a") for s in settings))],
            ["Supported after the control, Mistral Medium 3",
             *(P.f(get(s, "faithfulness", "all", "faithfulness_corrected", "judge_b")["value"]) for s in settings)],
            ["Unsupported claims per open answer, GPT-5.4 (95% CI)",
             *(ci2(P.f(get(s, "faithfulness", "all", "unsupported_claims_per_answer", "judge_a")["value"], 1),
                   row_of(chat, setting=s, judge="judge_a")["unsupported_low"], row_of(chat, setting=s, judge="judge_a")["unsupported_high"], 1)
               for s in settings)],
            ["Unsupported claims per open answer, Mistral Medium 3",
             *(P.f(get(s, "faithfulness", "all", "unsupported_claims_per_answer", "judge_b")["value"], 1) for s in settings)],
            ["Median prompt (tokens)", *(f"{int(P.rounded(get(s, 'system', 'open', 'prompt_tokens_median', None)['value'], 0)):,}" for s in settings)],
            ["Median latency, open answer", *(f"{P.f(get(s, 'system', 'open', 'latency_s_median', None)['value'], 0)} s" for s in settings)],
            ["Cost per open answer^a", *(P.usd(get(s, "system", "open", "cost_usd_per_answer", None)["value"]) for s in settings)]]
    return frame(["Measure", "k = 5", "k = 10", "k = 20", "k = 30", "Summary mode, k = 30"], rows)


ABLATION_ROWS = [("judge_a_legal_accuracy", "Legal accuracy (1–5)"), ("judge_a_fidelity_to_facts", "Fidelity to facts (1–5)"),
                 ("judge_a_use_of_precedents", "Use of precedents (1–5)"), ("judge_a_structure", "Structure (1–5)"),
                 ("judge_a_persuasiveness", "Persuasiveness (1–5)"), ("judge_a_rubric_mean", "Rubric mean"),
                 ("recall", "Argument recall"), ("accepted_raised", "Accepted argument raised ({n} granted or partly granted)"),
                 ("template_coverage", "Template coverage")]


@table("Table_12", "Drafting ablation without fact controls (rubric by GPT-5.4, per-notice means; * different from the full "
                   "pipeline after Holm correction).")
def table_12(S: P.Sources, a: str) -> pd.DataFrame:
    t = S.csv("a4_v26_ablation", a)
    t = t[t["analysis"] == "main"].set_index("metric")
    inv = S.csv("a4_v26_invented", a).set_index("mode")
    raw_p = S.json("review_summary", a)["a4"]["ablation_raw_invented_v2.6"]["friedman_p"]
    modes = S.cfg["labels"]["modes"]
    rows = []
    for metric, label in ABLATION_ROWS:
        r = t.loc[metric]
        cells = [P.f(r[f"mean_{m}"], 2) + ("" if m == "full" or r[f"holm_p_{m}"] >= 0.05 else "*") for m in MODES]
        rows.append([label.format(n=int(r["notices"])), *cells, P.pval(r["friedman_p"])])
    rows.append(["Invented case facts per draft (range)",
                 *(ci2(P.f(inv.loc[m, "estimated_invented"], 2), inv.loc[m, "low"], inv.loc[m, "high"], 2) for m in MODES), P.pval(raw_p)])
    rows.append(["Drafts with the past-offenses claim", *(P.pct(inv.loc[m, "past_offences_claim_share"], 0) for m in MODES), ""])
    return frame(["Measure", *(modes[m] for m in MODES), "Friedman p"], rows)


VERSION_ROWS = [("estimated_invented", "Invented case facts per draft", 1), ("judge_a_fidelity_to_facts", "Fidelity to facts, GPT-5.4 (1–5)", 2),
                ("judge_gemini_fidelity_to_facts", "Fidelity to facts, same-family judge (1–5)", 2),
                ("judge_b_fidelity_to_facts", "Fidelity to facts, Mistral Medium 3 (1–5)", 2),
                ("judge_a_legal_accuracy", "Legal accuracy, GPT-5.4 (1–5)", 2), ("judge_b_legal_accuracy", "Legal accuracy, Mistral Medium 3 (1–5)", 2),
                ("judge_a_use_of_precedents", "Use of precedents, GPT-5.4 (1–5)", 2), ("judge_a_structure", "Structure, GPT-5.4 (1–5)", 2),
                ("judge_a_persuasiveness", "Persuasiveness, GPT-5.4 (1–5)", 2), ("recall", "Argument recall", 2),
                ("accepted_raised", "Accepted argument raised (granted or partly granted)", 2), ("template_coverage", "Template coverage", 2),
                ("cost_usd", "Cost per draft", None)]


@table("Table_13", "Drafts without and with the fact controls (all five conditions pooled per notice; written drafts only; "
                   "Holm correction over the 13 rows).")
def table_13(S: P.Sources, a: str) -> pd.DataFrame:
    t = S.csv("review_a4", a).set_index("metric")
    rows = []
    for metric, label, digits in VERSION_ROWS:
        r = t.loc[metric]
        fmt = P.usd if digits is None else (lambda v, d=digits: P.f(v, d))
        rows.append([label, fmt(r["mean_a"]), fmt(r["mean_b"]), f"{int(r['notices_higher_in_b'])} / {int(r['notices_lower_in_b'])}",
                     P.pval(r["wilcoxon_p"]), P.pval(r["p_holm"])])
    return frame(["Measure", "Without", "With", "Notices higher / lower", "Wilcoxon p", "Holm p"], rows)


# =========================================================================================== figures

@figure("Figure_1", "Components of the precedent assistant and the research question that evaluates each (diagram).")
def figure_1(S: P.Sources, a: str):
    blue = "#1f5fbf"
    n = S.json("review_summary", a)["corpus"]["decisions"]
    with plt.rc_context({"font.size": 10, "font.family": "DejaVu Sans"}):
        fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(0, 100); ax.set_ylim(12, 56); ax.axis("off")

    def box(x, y, w, h, t, fc="#f2f2f2", ec="#444", fs=7.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)

    def arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1, color="#333"))

    def tag(x, y, t):
        ax.text(x, y, t, ha="center", va="center", fontsize=8.5, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25", fc=blue, ec="none"))
    box(1, 42, 18, 10, f"CRSNSP decisions\n({n:,}; public)\nreport, vote, legal basis,\npenalty, outcome")
    box(23, 47, 17, 6, "Full report\nembedding")
    box(23, 38, 17, 7, "Extractive\ncompression\n→ embedding")
    box(45, 42, 14, 10, "Fused vector\n(unit-length sum)", fc="#dbe7f7")
    arr(19, 49, 23, 50); arr(19, 45, 23, 42); arr(40, 50, 45, 48.5); arr(40, 41.5, 45, 45)
    box(64, 47, 18, 6, "Similarity retrieval\n(10 nearest decisions)"); tag(86, 50, "RQ1")
    box(64, 38, 18, 6, "2-D similarity map\n(UMAP)"); tag(86, 41, "RQ2")
    arr(59, 48.5, 64, 50); arr(59, 45, 64, 41)
    box(1, 22, 17, 8, "User's case\n(uploaded notice)", fc="#fff3e6")
    box(23, 22, 17, 8, "Same vector;\nplaced on the map")
    box(45, 21, 14, 10, "10 most similar\ndecisions\npre-selected\n(user may change)", fc="#dbe7f7")
    arr(18, 26, 23, 26); arr(40, 26, 45, 26)
    box(64, 26, 18, 7, "Chat over whole cases\n+ literal-quote check"); tag(86, 29.5, "RQ3")
    box(64, 15, 18, 8, "Defense drafting\n(precedents, template,\nfact controls)"); tag(86, 19, "RQ4")
    arr(59, 27.5, 64, 29.5); arr(59, 24, 64, 20)
    ax.text(92, 50, "silver labels,\naudited", fontsize=8, va="center"); ax.text(92, 41, "neighborhood\nmetrics", fontsize=8, va="center")
    ax.text(92, 29.5, "validated\nLLM judges", fontsize=8, va="center"); ax.text(92, 19, "ablation,\nblind audit", fontsize=8, va="center")
    return fig


FIG2_STYLE = {"Granted": ("#0072B2", "o"), "Partly granted": ("#F2C230", "^"), "Dismissed": ("#D55E00", "s"),
              "Not admitted": ("#8C8C8C", "D"), "Closed": ("#000000", "X")}


def _map_points(S: P.Sources, a: str) -> pd.DataFrame:
    xy = np.load(S.path("map_coords", a))
    hashes = S.text("map_hashes", a).split()
    labels = pd.read_parquet(S.path("silver_labels", a), columns=["acordao_hash", "outcome"])
    pts = pd.DataFrame({"acordao_hash": hashes, "x": xy[:, 0], "y": xy[:, 1]}).merge(labels, on="acordao_hash", how="left")
    if pts["outcome"].isna().any() or len(pts) != len(hashes):
        raise ValueError("every decision of the map must have an outcome label")
    pts["class"] = pts["outcome"].map(OUTCOMES)
    return pts


def _scatter_outcomes(ax, pts: pd.DataFrame, size: float, edge: bool) -> None:
    for name in ("Granted", "Dismissed", "Partly granted", "Not admitted", "Closed"):      # drawing order of the printed figure
        colour, marker = FIG2_STYLE[name]
        p = pts[pts["class"] == name]
        ax.scatter(p["x"], p["y"], s=size * (.85 if marker in "sD" else 1.15), c=colour, marker=marker,
                   linewidths=.4 if edge else 0, edgecolors="#333333" if edge else "white", zorder=2)


@figure("Figure_2", "Similarity map shown by the assistant: (a) the decisions of the corpus colored by outcome, from the "
                    "served map's coordinates; (b) the region around an uploaded fictitious notice with its ten pre-selected "
                    "decisions, drawn only when results/fig2_example.json holds the assistant's placement of that notice.")
def figure_2(S: P.Sources, a: str):
    pts = _map_points(S, a)
    try:
        ex = S.json("fig2_example", a)
    except P.MissingOptionalSource:
        ex = None
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42}):
        if ex is None:
            fig, axes = plt.subplots(1, 1, figsize=(4.4, 3.75))
            axes = [axes]
        else:
            fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.75), gridspec_kw={"width_ratios": [1.25, 1]})
        _scatter_outcomes(axes[0], pts, 7, edge=False)
        axes[0].set_title(f"{'(a) ' if ex else ''}Full corpus ({len(pts):,} decisions)", fontsize=9, loc="left")
        handles = [Line2D([], [], ls="", marker=m, ms=5.5, mfc=c, mec="none", label=n) for n, (c, m) in FIG2_STYLE.items()]
        if ex is not None:
            x0, x1, y0, y1 = ex["region"]
            axes[0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#444", lw=.8, ls="--", zorder=5))
            near = pts[pts["x"].between(x0, x1) & pts["y"].between(y0, y1)]
            _scatter_outcomes(axes[1], near, 26, edge=True)
            ring = pts[pts["acordao_hash"].isin(ex["preselected"])]
            for ax, size in ((axes[0], 7), (axes[1], 26)):
                ax.scatter(ring["x"], ring["y"], s=size * 4, facecolors="none", edgecolors="black", linewidths=1.2 if size > 7 else .8, zorder=3)
                ax.scatter([ex["notice_xy"][0]], [ex["notice_xy"][1]], s=size * (5 if size > 7 else 7), marker="*", c="#8E2BAF",
                           edgecolors="white", linewidths=.5, zorder=4)
            axes[1].set(xlim=(x0, x1), ylim=(y0, y1))
            axes[1].set_title("(b) Region around the uploaded notice", fontsize=9, loc="left")
            handles += [Line2D([], [], ls="", marker="*", ms=10, mfc="#8E2BAF", mec="none", label="Uploaded notice"),
                        Line2D([], [], ls="", marker="o", ms=7.5, mfc="none", mec="black", mew=1.2, label="Pre-selected (10 most similar)")]
        for ax in axes:
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(True); s.set_color("#9e9e9e"); s.set_linewidth(.6)
        fig.legend(handles=handles, loc="lower center", ncol=4 if ex else 3, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, .11 if ex else .13, 1, 1))
    return fig


@figure("Figure_3", "nDCG@10 of the nine retrieval methods under the six relevance definitions (common subset); the dotted "
                    "line marks the fused vector.")
def figure_3(S: P.Sources, a: str):
    blue, grey = "#1f5fbf", "#666666"
    t = S.csv("a1_main", a)
    t = t[(t["scope"] == "comparison_set") & (t["metric"] == "nDCG@10")].set_index(["method", "relevance"])["mean"]
    labels = dict(S.cfg["labels"]["methods"])
    labels["M3"] = labels["M3"].replace(" (", "\n(")
    defs = ["Legal basis\n(strict)", "Legal basis\n(relaxed)", "Infringed\nprovision", "Category\n(Gemini)",
            "Category\n(Mistral, blind)", "Category\n(any shared)"]
    with plt.rc_context({"font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False}):
        fig, axs = plt.subplots(1, 6, figsize=(11, 3.9), sharey=True)
        for j, (ax, rel) in enumerate(zip(axs, RELEVANCE)):
            for i, m in enumerate(FIGURE3_ORDER):
                y, v = len(FIGURE3_ORDER) - 1 - i, _as_printed(t[(m, rel)], 3)
                if m == "M4":
                    ax.plot(v, y, marker="D", ms=8, color=blue, zorder=3)
                elif m in SAME_PROVIDER:
                    ax.plot(v, y, marker="o", ms=6, color=grey)
                else:
                    ax.plot(v, y, marker="s", ms=6, mfc="white", color=grey)
            ax.axvline(_as_printed(t[("M4", rel)], 3), color=blue, lw=0.6, ls=":")
            ax.set_xlabel(defs[j], fontsize=9); ax.margins(x=0.12); ax.grid(axis="x", color="#e5e5e5"); ax.tick_params(axis="x", labelsize=8)
            ax.spines["left"].set_visible(j == 0); ax.tick_params(axis="y", length=0)
        axs[0].set_yticks(range(len(FIGURE3_ORDER)))
        axs[0].set_yticklabels([labels[m] for m in FIGURE3_ORDER][::-1], fontsize=9)
    return fig


def _as_printed(x, digits: int) -> float:
    """A value as the paper prints it (rounded half up), which is what the figure plots."""
    return float(P.f(x, digits).replace("−", "-"))


@figure("Figure_4", "Unsupported claims per open answer (95% intervals over questions), median latency and cost per open "
                    "answer by the number of decisions in the context; open markers: summary mode at k = 30.")
def figure_4(S: P.Sources, a: str):
    t, chat = S.csv("a5_context", a), S.csv("review_chat", a)
    blue, orange, grey, grid = "#0072B2", "#D55E00", "#555555", "#e5e5e5"
    k = [5, 10, 20, 30]

    def unsupported(setting, judge):
        v = row_of(t, setting=setting, section="faithfulness", group="all", metric="unsupported_claims_per_answer", rater=judge)["value"]
        c = row_of(chat, setting=setting, judge=judge)
        return tuple(_as_printed(x, 1) for x in (v, c["unsupported_low"], c["unsupported_high"]))

    def system(setting, metric, digits):
        return _as_printed(row_of(t, setting=setting, section="system", group="open", metric=metric, rater=None)["value"], digits)

    gpt = [unsupported(s, "judge_a") for s in ("k5", "k10", "k20", "k30")]
    mis = [unsupported(s, "judge_b") for s in ("k5", "k10", "k20", "k30")]
    sg, sm = unsupported("h30", "judge_a"), unsupported("h30", "judge_b")

    def bars(ax, xs, rows, **kw):
        y = [r[0] for r in rows]
        ax.errorbar(xs, y, yerr=[[r[0] - r[1] for r in rows], [r[2] - r[0] for r in rows]], capsize=2.5, elinewidth=1, lw=1.6, ms=5.5, **kw)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.95))
        bars(ax[0], [x - .35 for x in k], gpt, color=blue, marker="o", label="GPT-5.4")
        bars(ax[0], [x + .35 for x in k], mis, color=orange, marker="s", ls="--", label="Mistral Medium 3")
        bars(ax[0], [32.6], [sg], color=blue, marker="o", mfc="white", ls="")
        bars(ax[0], [34.2], [sm], color=orange, marker="s", mfc="white", ls="")
        ax[0].set(ylabel="Unsupported claims per answer", ylim=(0, 23), xlim=(3, 36))
        ax[1].plot(k, [system(s, "latency_s_median", 0) for s in ("k5", "k10", "k20", "k30")], "-o", color=grey, ms=5.5)
        ax[1].plot(30, system("h30", "latency_s_median", 0), "o", mfc="white", color=grey, ms=5.5)
        ax[1].set(ylabel="Median latency (s)", ylim=(0, 60), xlim=(3, 32))
        ax[2].plot(k, [system(s, "cost_usd_per_answer", 3) for s in ("k5", "k10", "k20", "k30")], "-o", color=grey, ms=5.5)
        ax[2].plot(30, system("h30", "cost_usd_per_answer", 3), "o", mfc="white", color=grey, ms=5.5)
        ax[2].set(ylabel="Cost per answer (USD)", ylim=(0, .18), xlim=(3, 32))
        for x in ax:
            x.set_xticks(k); x.grid(axis="y", color=grid); x.set_axisbelow(True); x.set_xlabel("Decisions in the context (k)")
        fig.legend(handles=[Line2D([], [], ls="-", marker="o", color=blue, ms=5.5, label="GPT-5.4"),
                            Line2D([], [], ls="--", marker="s", color=orange, ms=5.5, label="Mistral Medium 3"),
                            Line2D([], [], ls="-", marker="o", color=grey, ms=5.5, label="System"),
                            Line2D([], [], ls="", marker="o", color=grey, mfc="white", ms=5.5, label="Open markers: summary mode, k = 30")],
                   loc="lower center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0, .08, 1, 1))
    return fig


@figure("Figure_5", "Invented case facts per draft without and with the fact controls, by ablation condition: estimates "
                    "corrected by the blind audit, with the ranges from the audit's Wilson bounds.")
def figure_5(S: P.Sources, a: str):
    blue, orange, grid = "#0072B2", "#D55E00", "#e5e5e5"
    v6, v7 = S.csv("a4_v26_invented", a).set_index("mode"), S.csv("a4_v27_invented", a).set_index("mode")
    modes = S.cfg["labels"]["modes"]

    def rows(t):
        return [tuple(_as_printed(t.loc[m, c], 2) for c in ("estimated_invented", "low", "high")) for m in MODES]
    without, with_ = rows(v6), rows(v7)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(6.2, 2.9))
        for i in range(len(MODES)):
            y = len(MODES) - 1 - i
            for t, d, c, m, lab in ((without, .15, orange, "s", "Without fact controls"), (with_, -.15, blue, "D", "With fact controls")):
                ax.plot(t[i][1:], [y + d] * 2, color=c, lw=2.2, solid_capstyle="butt")
                ax.plot(t[i][0], y + d, m, color=c, ms=7, mec="white", label=lab if i == 0 else None)
        ax.set_yticks(range(len(MODES))); ax.set_yticklabels([modes[m] for m in MODES][::-1], fontsize=9)
        ax.set(xlim=(0, 5.6), xlabel="Invented case facts per draft (audited estimate and range)")
        ax.grid(axis="x", color=grid); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .93))
    return fig


# =========================================================================================== comparison

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def docx_tables(path: Path) -> list[list[list[str]]]:
    """The tables of a .docx as printed with tracked changes accepted: the text of w:t (w:delText is deleted text)."""
    root = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    out = []
    for tbl in root.iter(W + "tbl"):
        rows = []
        for tr in tbl.findall(W + "tr"):
            cells = []
            for tc in tr.findall(W + "tc"):
                paras = ["".join(t.text or "" for t in p.iter(W + "t")) for p in tc.iter(W + "p")]
                cells.append("\n".join(x for x in paras if x))
            rows.append(cells)
        out.append(rows)
    return out


def _norm_cell(s: str) -> str:
    s = str(s).replace("\u2212", "-").replace("\u2013", "-").replace("^", "").replace("\u2019", "'")
    return re.sub(r"\s+", " ", s).strip()


def compare_tables(built: dict[str, pd.DataFrame], docx: Path) -> tuple[str, int]:
    printed = docx_tables(docx)
    lines, n_diff = [f"# Rebuilt tables against the manuscript", "", f"Manuscript: `{docx.name}` (tracked changes accepted).", ""], 0
    for i, rows in enumerate(printed, 1):
        name = f"Table_{i}"
        if name not in built:
            lines += [f"## {name}", "", "Not rebuilt in this run.", ""]
            continue
        ours = [list(built[name].columns)] + built[name].astype(str).values.tolist()
        diffs = []
        if len(ours) != len(rows) or any(len(a) != len(b) for a, b in zip(ours, rows)):
            diffs.append(f"shape: rebuilt {len(ours)} rows x {len(ours[0])}, printed {len(rows)} rows x {len(rows[0])}")
        for r, (a, b) in enumerate(zip(ours, rows)):
            for c, (x, y) in enumerate(zip(a, b)):
                if _norm_cell(x) != _norm_cell(y):
                    where = "header" if r == 0 else f"row {r} ({_norm_cell(a[0])[:50]})"
                    diffs.append(f"{where}, column {c + 1} ({_norm_cell(ours[0][c])[:40]}): printed {_norm_cell(y)!r}, files give {_norm_cell(x)!r}")
        n_diff += len(diffs)
        cells = sum(len(r) for r in rows)
        lines += [f"## {name}", "", f"{cells} printed cells; {'all equal' if not diffs else f'{len(diffs)} differ'}.", ""]
        lines += [f"- {d}" for d in diffs] + ([""] if diffs else [])
    return "\n".join(lines), n_diff


# =========================================================================================== main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", help="write tables/ and figures/ under this folder instead of the paper folder")
    ap.add_argument("--only", nargs="+", help="build only these assets (e.g. Table_5 Figure_4)")
    ap.add_argument("--compare", help="a manuscript .docx whose tables the rebuilt ones are compared with (read only)")
    ap.add_argument("--allow-stale", action="store_true", help="build even if a pinned source is not the newest version")
    args = ap.parse_args()

    cfg = load_config("paper_assets")
    S = P.Sources(cfg, allow_stale=args.allow_stale)
    problems = S.check()
    if problems and not args.allow_stale:
        raise SystemExit("Pinned sources need attention (config/paper_assets.yaml):\n  " + "\n  ".join(problems))
    base = resolve(load_config("paths")["paper_folder"])
    if args.out_dir:
        tables_dir, figures_dir = Path(args.out_dir) / "tables", Path(args.out_dir) / "figures"
    else:
        if not base.is_dir():
            raise SystemExit(f"The paper folder ({base}) does not exist here: give --out-dir")
        tables_dir, figures_dir = base / cfg["output"]["tables"], base / cfg["output"]["figures"]
    for d in (tables_dir, figures_dir):
        for forbidden in cfg["output"].get("forbidden", []):
            if d.resolve().is_relative_to((base / forbidden).resolve()):
                raise SystemExit(f"{d} is inside {forbidden}, which this script never writes to")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(args.only) if args.only else None
    index = P.manifest_index()

    with RunManifest(SCRIPT, resolve(load_config("paths")["results"]), record_outputs=False,
                     params={"out_tables": str(tables_dir), "out_figures": str(figures_dir), "only": args.only,
                             "compare": Path(args.compare).name if args.compare else None,
                             "allow_stale": args.allow_stale, "stale": problems}) as run:
        records, built = [], {}
        for name, (fn, note) in TABLES.items():
            if wanted and name not in wanted:
                continue
            out = tables_dir / f"{name}.csv"
            try:
                tab = fn(S, name)
            except P.MissingOptionalSource as e:
                records.append((name, "table (not built)", [], f"{note} Not built: {e.note}."))
                continue
            tab.to_csv(out, index=False)
            built[name] = tab
            records.append((name, "table", [out], note))
        for name, (fn, note) in FIGURES.items():
            if wanted and name not in wanted:
                continue
            fig = fn(S, name)
            outs = []
            for fmt in cfg["output"]["figure_formats"]:
                out = figures_dir / f"{name}.{fmt}"
                fig.savefig(out, dpi=cfg["output"]["png_dpi"] if fmt == "png" else None, bbox_inches="tight",
                            metadata={"CreationDate": None} if fmt == "pdf" else None)
                outs.append(out)
            plt.close(fig)
            kind = "figure"
            if name == "Figure_2" and "fig2_example" in S.missing_optional():
                kind, note = "figure (panel (a) only)", f"{note} Panel (b) not drawn: {S.optional['fig2_example']}."
            records.append((name, kind, outs, note))

        rows = []
        for name, kind, outs, note in records:
            sources = sorted(S.used.get(name, set()))
            for src in sources:
                run.add_input(S.paths[src], asset=name)
            prod = {src: P.producer(S.paths[src], index) for src in sources}
            rows.append({"asset": name, "kind": kind, "files": "; ".join(o.name for o in outs), "note": note,
                         "sources": "; ".join(P.rel(S.paths[s]) for s in sources),
                         "source_sha256": "; ".join(sha256_file(S.paths[s])[:12] for s in sources),
                         "scripts": "; ".join(sorted({p[1] for p in prod.values() if p})) or "",
                         "run_manifests": "; ".join(f"{P.rel(S.paths[s])} <- {p[0]}" if p else
                                                    f"{P.rel(S.paths[s])} <- ({cfg.get('source_notes', {}).get(s, 'no run manifest')})"
                                                    for s, p in prod.items())})
            for o in outs:
                run.add_output(o, note)
        if not wanted:
            assets_path = tables_dir / "ASSETS.csv"
            pd.DataFrame(rows).to_csv(assets_path, index=False)
            run.add_output(assets_path, "index of the paper's assets and their sources")
        summary = {"tables": len(built), "figures": sum(r[1].startswith("figure") for r in records),
                   "partial": [r[0] for r in records if "only" in r[1]]}
        if args.compare:
            text, n_diff = compare_tables(built, Path(args.compare))
            cmp_path = tables_dir / "COMPARISON.md"
            cmp_path.write_text(text, encoding="utf-8")
            run.add_output(cmp_path, "rebuilt tables against the manuscript's")
            summary["cells_that_differ"] = n_diff
            print(f"comparison with {Path(args.compare).name}: {n_diff} cells differ -> {cmp_path}")
        run.data["summary"] = summary
        print(f"{summary['tables']} tables -> {tables_dir}\n{summary['figures']} figures -> {figures_dir}")
        if summary["partial"]:
            print("drawn in part (optional source absent):", ", ".join(summary["partial"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
