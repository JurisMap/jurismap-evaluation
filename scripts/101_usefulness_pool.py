"""A1, revision of the paper: a small pool of retrieved decisions for the author's blind judgment of usefulness.

The silver labels say whether two decisions rest on the same provisions, not whether one is a useful precedent
for the other. This pool checks the second question on a sample. No model call.

Queries: 20 decisions drawn at random (seed below) from the held-out half of Phase 4.1, one per process, all with
a decided merit. A query does not need a match under the silver labels, so decisions without one are covered too.
Pool: the three first decisions of three methods over the 2,390 decisions (the fused vector, the original method and
BM25), without the query's own process. Repeated decisions appear once.
Blinding: the sheet shows neither the method, nor the rank, nor any label of the benchmark; the order is random
within each query. The key is a separate file.

  python scripts/101_usefulness_pool.py            build the sheet and the key
  python scripts/101_usefulness_pool.py --score    after the marking: usefulness per method and per silver label

Outputs (never overwritten):
  results/a1_usefulness_pool.xlsx            the sheet to mark (`hugo_usefulness` 0, 1 or 2; `hugo_comment`)
  data/v2/a1_usefulness/key.csv              method ranks and silver labels of every pair
  results/a1_usefulness_scores.csv      (--score) per method and measure: value, bootstrap 95% CI, the fused vector's
                                        difference and paired randomisation p, Holm-adjusted over the two contrasts
                                        of each measure; useful@1: queries whose first decision is useful
  results/a1_usefulness_by_label.csv    (--score) usefulness of pairs with and without each silver label
  results/a1_usefulness_crosstab.csv    (--score) pairs by strict legal basis x category, with their marks
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from jm_eval import stats
from jm_eval.io import latest_artefact_path, load_config, new_artefact_path, resolve
from jm_eval.manifest import RunManifest
from jm_eval.retrieval import candidates as K
from jm_eval.retrieval import corpus as C
from jm_eval.retrieval import labels as L
from jm_eval.retrieval import lexical, metrics

SCRIPT = "101_usefulness_pool"
METHODS = ["M4", "M3", "M2"]
QUERIES, DEPTH, SEED, TEXT = 20, 3, 20261228, 6000
GUIDE = [
    ["What to do", "Take the query as the user's case. For each candidate decision, say how useful it would be as a precedent for that case."],
    ["2 = useful", "I would cite it, or rely on it to prepare the defense or the appeal: the charge and a question that decides the case are the same."],
    ["1 = partly useful", "Related. It helps with one point (for example the calculation of the fine, or a procedural ground), but I would not build on it."],
    ["0 = not useful", "I would not use it for this case."],
    ["How to judge", "Judge usefulness, not outcome: a decision that dismissed the appeal can be as useful as one that granted it."],
    ["Order", "Candidates are in random order within each query. Mark all candidates of a query together, if possible in one sitting."],
    ["Columns", "Only `hugo_usefulness` (0, 1 or 2) and `hugo_comment` (optional) are to be filled in. The link opens the full decision."],
]


def cut(text: str | None, limit: int = TEXT) -> str:
    text = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " [...]"


def pool(run: RunManifest) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg, labels_cfg, cand = C.methods_config(), L.settings(), K.settings()
    labels = C.load_labels()
    run.add_input(resolve(labels_cfg["corpus"]))
    corpus = C.load_corpus(["acordao_titulo", "acordao_url", "acordao_ementa", "acordao_relatorio", "acordao_acordao", "ano_sessoes"])
    assert corpus["acordao_hash"].tolist() == labels["acordao_hash"].tolist()
    held = ~K.development_mask(labels["process_group"].to_numpy(), cand["split"]["development_share"], load_config("seeds")["a1_selection_split"])
    merit = labels["outcome"].isin(["provido", "parcialmente_provido", "nao_provido"]).to_numpy()
    rng = np.random.default_rng(SEED)
    chosen, groups = [], set()
    for i in rng.permutation(np.flatnonzero(held & merit)):
        g = labels.at[i, "process_group"]
        if g not in groups:
            groups.add(g)
            chosen.append(int(i))
        if len(chosen) == QUERIES:
            break
    allowed = metrics.candidate_mask(labels["process_group"].to_numpy())
    threshold = labels_cfg["relevance"]["jaccard_threshold"]
    relevance = {n: L.build_relevance(labels, s, threshold) for n, s in cfg["relevance"].items() if n in ("R-base", "R-base-relaxed", "R-prov", "R-cat")}
    top = {}
    for m in METHODS:
        spec = cfg["methods"][m]
        if spec["kind"] == "bm25":
            sim = lexical.bm25_scores_from_counts(lexical.count_matrix(C.load_texts("report")[1]), spec["k1"], spec["b"])
        else:
            sim = metrics.cosine_similarity(C.method_vectors(m))
        top[m] = {q: np.argsort(-np.where(allowed[q], sim[q], -np.inf), kind="stable")[:DEPTH].tolist() for q in chosen}
    queries, pairs, key = [], [], []
    for n, q in enumerate(chosen, 1):
        qid, row = f"Q{n:02d}", corpus.iloc[q]
        queries.append({"query": qid, "title": row["acordao_titulo"], "year": row["ano_sessoes"], "url": row["acordao_url"], "headnote": cut(row["acordao_ementa"], 3000),
                        "report": cut(row["acordao_relatorio"])})
        union = sorted({c for m in METHODS for c in top[m][q]})
        for k, c in enumerate(rng.permutation(union), 1):
            d, pid = corpus.iloc[c], f"{qid}-{k:02d}"
            pairs.append({"pair": pid, "query": qid, "query_headnote": cut(row["acordao_ementa"], 1500), "candidate_title": d["acordao_titulo"],
                          "candidate_year": d["ano_sessoes"], "candidate_url": d["acordao_url"], "candidate_headnote": cut(d["acordao_ementa"], 3000),
                          "candidate_decision": cut(d["acordao_acordao"], 3000), "candidate_report": cut(d["acordao_relatorio"]),
                          "hugo_usefulness": None, "hugo_comment": None})
            key.append({"pair": pid, "query": qid, "query_hash": row["acordao_hash"], "candidate_hash": d["acordao_hash"],
                        **{f"rank_{m}": (top[m][q].index(c) + 1 if c in top[m][q] else None) for m in METHODS},
                        **{name: bool(rel[q, c]) for name, rel in relevance.items()}, "query_has_strict_match": bool(relevance["R-base"][q].any())})
    return pd.DataFrame(queries), pd.DataFrame(pairs), pd.DataFrame(key)


def style(book) -> None:
    widths = {"title": 30, "url": 14, "headnote": 60, "report": 90, "query_headnote": 45, "candidate_title": 26, "candidate_url": 14,
              "candidate_headnote": 55, "candidate_decision": 55, "candidate_report": 70, "hugo_usefulness": 16, "hugo_comment": 34}
    for name in ("mark", "queries"):
        sheet = book[name]
        for column, cell in enumerate(sheet[1], 1):
            letter = get_column_letter(column)
            sheet.column_dimensions[letter].width = widths.get(cell.value, 10)
            cell.font, cell.fill = Font(bold=True), PatternFill("solid", fgColor="D9E2F3")
            for row in range(2, sheet.max_row + 1):
                target = sheet.cell(row, column)
                target.alignment = Alignment(wrap_text=True, vertical="top")
                if str(cell.value).startswith("hugo_"):
                    target.fill = PatternFill("solid", fgColor="FFF2CC")
                if str(cell.value).endswith("url") and target.value:
                    target.hyperlink, target.value, target.font = target.value, "open", Font(color="0563C1", underline="single")
        for row in range(2, sheet.max_row + 1):
            sheet.row_dimensions[row].height = 230
        sheet.freeze_panes = "D2" if name == "mark" else "B2"
        sheet.auto_filter.ref = sheet.dimensions
    mark = book["mark"]
    letter = next(get_column_letter(c.column) for c in mark[1] if c.value == "hugo_usefulness")
    rule = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True)
    mark.add_data_validation(rule)
    rule.add(f"{letter}2:{letter}{mark.max_row}")
    guide = book["guide"]
    guide.column_dimensions["A"].width, guide.column_dimensions["B"].width = 20, 110
    for a, b in guide.iter_rows():
        a.font, b.alignment, a.alignment = Font(bold=True), Alignment(wrap_text=True, vertical="top"), Alignment(vertical="top")


def build() -> int:
    paths = load_config("paths")
    out = resolve(paths["data"]["v2"]) / "a1_usefulness"
    out.mkdir(parents=True, exist_ok=True)
    with RunManifest(SCRIPT, resolve(paths["results"]), params={"methods": METHODS, "queries": QUERIES, "depth": DEPTH}, seeds={"pool": SEED}) as run:
        queries, pairs, key = pool(run)
        path = new_artefact_path(resolve(paths["results"]) / "a1_usefulness_pool.xlsx")
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            pd.DataFrame(GUIDE).to_excel(writer, sheet_name="guide", index=False, header=False)
            pairs.to_excel(writer, sheet_name="mark", index=False)
            queries.to_excel(writer, sheet_name="queries", index=False)
            style(writer.book)
        run.add_output(path, "A1 (revision): pool of retrieved decisions for the author's blind judgment of usefulness")
        key_path = new_artefact_path(out / "key.csv")
        key.to_csv(key_path, index=False)
        run.add_output(key_path, "A1 (revision): key of the usefulness pool")
        run.data["summary"] = {"queries": len(queries), "pairs": len(pairs), "queries_with_a_strict_match": int(key.groupby("query")["query_has_strict_match"].first().sum())}
        print(run.data["summary"])
    return 0


def score() -> int:
    paths = load_config("paths")
    results = resolve(paths["results"])
    sheet, key_path = latest_artefact_path(results / "a1_usefulness_pool.xlsx"), latest_artefact_path(resolve(paths["data"]["v2"]) / "a1_usefulness" / "key.csv")
    marks = pd.read_excel(sheet, sheet_name="mark")[["pair", "hugo_usefulness"]]
    if marks["hugo_usefulness"].isna().any() or not marks["hugo_usefulness"].isin([0, 1, 2]).all():
        print(f"{int(marks['hugo_usefulness'].isna().sum())} pairs have no mark; every pair needs 0, 1 or 2")
        return 1
    seed = load_config("seeds")["bootstrap"]
    with RunManifest(SCRIPT, results, params={"step": "score"}, seeds={"bootstrap": seed}) as run:
        run.add_input(sheet)
        run.add_input(key_path)
        table = pd.read_csv(key_path).merge(marks, on="pair", validate="one_to_one")
        rows, per = [], {}
        for m in METHODS:
            part = table[table[f"rank_{m}"].notna()].groupby("query")["hugo_usefulness"]
            per[m] = pd.DataFrame({"mean": part.mean(), "useful": part.apply(lambda v: (v == 2).mean()), "useful_or_partly": part.apply(lambda v: (v >= 1).mean())})
            for name in per[m]:
                v = per[m][name].to_numpy()
                low, high = stats.bootstrap_mean_ci(v, resamples=10000, seed=seed)
                diff, p = (None, None) if m == "M4" else stats.paired_randomisation_test(per["M4"][name].to_numpy(), v, permutations=10000, seed=seed)
                rows.append({"method": m, "measure": f"{name}@{DEPTH}", "queries": len(v), "value": v.mean(), "ci_low": float(low), "ci_high": float(high), "fused_minus_method": diff, "p": p})
            first = table[table[f"rank_{m}"] == 1].set_index("query")["hugo_usefulness"]
            rows.append({"method": m, "measure": "useful@1", "queries": len(first), "value": (first == 2).mean(), "useful_queries": int((first == 2).sum())})
        rows = pd.DataFrame(rows)
        # Holm over the two planned contrasts of each measure (the fused vector against each other method), as in the paper.
        rows["p_holm"] = np.nan
        for measure, g in rows[rows["p"].notna()].groupby("measure"):
            rows.loc[g.index, "p_holm"] = stats.holm(g["p"].to_numpy())
        labels = [{"label": n, "same_label": s, "pairs": len(g), "useful": (g["hugo_usefulness"] == 2).mean(), "useful_or_partly": (g["hugo_usefulness"] >= 1).mean()}
                  for n in ("R-base", "R-base-relaxed", "R-prov", "R-cat") for s, g in table.groupby(n)]
        # Pairs by the strict legal basis and the Gemini category together, with the marks (e.g. useful pairs without the
        # strict legal basis that share the category).
        cross = (table.assign(mark=table["hugo_usefulness"].map({2: "useful", 1: "partly_useful", 0: "not_useful"}))
                 .pivot_table(index=["R-base", "R-cat"], columns="mark", values="pair", aggfunc="count", fill_value=0)
                 .reindex(columns=["useful", "partly_useful", "not_useful"], fill_value=0).reset_index()
                 .rename(columns={"R-base": "same_strict_legal_basis", "R-cat": "same_category"}))
        cross.columns.name = None
        cross.insert(2, "pairs", cross[["useful", "partly_useful", "not_useful"]].sum(axis=1))
        for name, frame in (("a1_usefulness_scores.csv", rows), ("a1_usefulness_by_label.csv", pd.DataFrame(labels)),
                            ("a1_usefulness_crosstab.csv", cross)):
            path = new_artefact_path(results / name)
            frame.to_csv(path, index=False, float_format="%.6g")
            run.add_output(path, "A1 (revision): usefulness of retrieved decisions")
            print(frame.round(3).to_string(index=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", action="store_true", help="score the marked sheet")
    return score() if ap.parse_args().score else build()


if __name__ == "__main__":
    raise SystemExit(main())
