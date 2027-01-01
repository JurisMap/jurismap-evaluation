"""Checks added in the revision of the paper (2026-12-28). No model call: every number comes from released files.

A1 (retrieval, the paper's Section 5.1):
  - every method on the held-out queries of Phase 4.1, which took no part in choosing the fused vector;
  - reciprocal rank fusion (RRF, k = 60) of the fused vector with each lexical baseline;
  - a plain ensemble without compression: the full report's similarity plus the original method's;
  - the gain of the fused vector over the full report by report length (tokens of the embedding call);
  - Kendall's tau between the method rankings under each relevance definition;
  - the test notices of A4 as queries: rank of the source decision, precedents with the notice's legal basis;
  - coverage of the legal-basis label by outcome.
A3 and A5 (chat, Sections 5.3): bootstrap intervals over questions of the supported share after the check
against the full decisions, and of the unsupported claims per answer at each context size.
A5 summary mode (Section 5.3, note to Table 11): the one-off cost of summarising a case set at k = 30.
A3 claim audit (Section 5.3): Cohen's kappa of each verifier against the author's blind labels, supported
against not supported, on the claims of the audit sheet that scripts/71 applied.
A2 (Section 5.2): nearest neighbours shared by the served map and the embedding space, and by two seeds, as counts.
Corpus (Section 3.1, Table 2): decisions, sessions, period and outcomes as evaluated.
A4 (drafting, Section 5.4): v2.6 against v2.7 with the Mistral rows and the Holm correction, the raw passages
classified as invented, the interval of the estimated reduction, the ablation of the raw passages, and the
[VERIFICAR] markers per written v2.7 draft.

Outputs (never overwritten): results/review_a1_checks.csv, results/review_chat_intervals.csv,
results/review_a4_versions.csv, results/review_summary.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, kendalltau, wilcoxon

from jm_eval import stats
from jm_eval.drafting import compare as V
from jm_eval.mapping import metrics as M
from jm_eval.io import latest_artefact_path, load_config, new_artefact_path, resolve
from jm_eval.manifest import RunManifest
from jm_eval.retrieval import candidates as K
from jm_eval.retrieval import corpus as C
from jm_eval.retrieval import labels as L
from jm_eval.retrieval import lexical, metrics

SCRIPT = "100_review_checks"
METHODS = ["M4", "M5", "M3", "M4b", "M4c", "M1", "M2", "M6", "M7"]
RRF_K = 60
RESAMPLES = 10000
VERIFY = re.compile(r"\[VERIFICAR:[^\]]*\]")   # as scripts/92 counts the markers
SERVED_SETTING = "umap_n10_d0"      # config/a2_map.yaml version_settings.v2, as scripts/50 names its fits
SUMMARY_PROMPT_TOKENS = 60000      # an h30 answer above this prompt size paid for its case set's summaries
AUDIT_SHEET = "results/a3_claim_audit_3.xlsx"   # the marked sheet scripts/71 --apply read (its run manifest)
NEW_METRICS = {"judge_b_fidelity_to_facts": "Fidelity to facts, Mistral Medium 3 (1-5)",
               "judge_b_legal_accuracy": "Legal accuracy, Mistral Medium 3 (1-5)"}


def ranks(similarity: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    masked = np.where(allowed, similarity, -np.inf)
    order = np.argsort(-masked, axis=1, kind="stable")
    out = np.empty_like(order)
    np.put_along_axis(out, order, np.arange(1, order.shape[1] + 1)[None, :].repeat(len(order), 0), axis=1)
    return out


def contrast(x: np.ndarray, y: np.ndarray, seed: int) -> dict:
    diff, p = stats.paired_randomisation_test(x, y, permutations=RESAMPLES, seed=seed)
    low, high = stats.bootstrap_mean_ci(x - y, resamples=RESAMPLES, seed=seed, chunk=200)
    return {"queries": len(x), "diff": float(diff), "ci_low": float(low), "ci_high": float(high), "p": float(p)}


def retrieval(run: RunManifest, seed: int) -> tuple[pd.DataFrame, dict]:
    cfg, labels_cfg, cand = C.methods_config(), L.settings(), K.settings()
    labels = C.load_labels()
    run.add_input(resolve(labels_cfg["corpus"]))
    threshold = labels_cfg["relevance"]["jaccard_threshold"]
    development = K.development_mask(labels["process_group"].to_numpy(), cand["split"]["development_share"],
                                     load_config("seeds")["a1_selection_split"])
    counts = lexical.count_matrix(C.load_texts("report")[1])
    tokens = pd.read_parquet(latest_artefact_path(C.embeddings_dir() / "a1_embedding_inputs.parquet"))
    tokens = tokens[tokens["method"] == "M5"].set_index("acordao_hash")["token_count"]
    rows, summary = [], {"tau_with_strict": {}, "fused_minus_full_by_length": []}
    scopes = {"comparison_set": np.flatnonzero(labels["in_comparison_set"].to_numpy()), "v2": np.arange(len(labels))}
    for scope, idx in scopes.items():
        sub = labels.iloc[idx].reset_index(drop=True)
        allowed = metrics.candidate_mask(sub["process_group"].to_numpy())
        rel = {n: L.build_relevance(sub, s, threshold) for n, s in cfg["relevance"].items() if labels[s["source"]].notna().any()}
        sims = {}
        for m in METHODS:
            spec = cfg["methods"][m]
            if spec["kind"] == "tfidf":
                sims[m] = lexical.tfidf_similarity_from_counts(counts[idx])
            elif spec["kind"] == "bm25":
                sims[m] = lexical.bm25_scores_from_counts(counts[idx], spec["k1"], spec["b"])
            else:
                sims[m] = metrics.cosine_similarity(C.method_vectors(m)[idx])
        r = {m: ranks(sims[m], allowed) for m in ("M4", "M1", "M2")}
        sims["M4+M1 (RRF)"] = 1 / (RRF_K + r["M4"]) + 1 / (RRF_K + r["M1"])
        sims["M4+M2 (RRF)"] = 1 / (RRF_K + r["M4"]) + 1 / (RRF_K + r["M2"])
        sims["M5+M3 (ensemble)"] = sims["M5"] + sims["M3"]
        held = ~development[idx]
        rank_table = {}
        for name, matrix in rel.items():
            per = {m: metrics.per_query_metrics(s, matrix, allowed) for m, s in sims.items()}
            for split, mask in (("all", np.ones(len(idx), bool)), ("held_out", held)):
                for m, frame in per.items():
                    f = frame[mask[frame.index]]
                    rows.append({"scope": scope, "split": split, "relevance": name, "method": m, "queries": len(f),
                                 **{k: f[k].mean() for k in ("nDCG@10", "P@10", "R@5", "MAP", "mAR")}})
            rank_table[name] = [per[m]["nDCG@10"].mean() for m in METHODS]
            if name != "R-base":
                continue
            q = per["M4"].index.to_numpy()
            val = {m: f["nDCG@10"].to_numpy() for m, f in per.items()}
            for other in ("M5", "M3"):
                summary[f"{scope}_held_out_M4-{other}"] = contrast(val["M4"][held[q]], val[other][held[q]], seed)
            length = tokens.reindex(sub["acordao_hash"]).to_numpy()[q]
            for label, sel in (("up to 512", length <= 512), ("513 to 2048", (length > 512) & (length <= 2048)), ("over 2048", length > 2048)):
                if sel.sum() > 10:
                    summary["fused_minus_full_by_length"].append({"scope": scope, "tokens": label, **contrast(val["M4"][sel], val["M5"][sel], seed)})
        summary["tau_with_strict"][scope] = {n: round(float(kendalltau(rank_table["R-base"], v).statistic), 3)
                                             for n, v in rank_table.items() if n != "R-base"}
    labelled = labels["base_key"].notna()
    summary["legal_basis_coverage_by_outcome"] = {str(k): [int(v.sum()), int(len(v))] for k, v in labelled.groupby(labels["outcome"])}
    precedents_path = resolve(load_config("paths")["data"]["v2"]) / "a4" / "precedents.json"
    run.add_input(precedents_path)
    fixed = json.loads(precedents_path.read_text(encoding="utf-8"))
    notices = [json.loads(line) for line in latest_artefact_path(precedents_path.parent / "notices.jsonl").read_text(encoding="utf-8").splitlines()]
    key = labels.set_index("acordao_hash")["base_key"]
    shares = {n["notice_id"]: float(np.mean([key[h] == key[n["acordao_hash"]] for h in fixed[n["notice_id"]]["precedents"]])) for n in notices if n["notice_id"] in fixed}
    in_ten = {n["notice_id"]: n["acordao_hash"] in fixed[n["notice_id"]]["preselected"] for n in notices if n["notice_id"] in fixed}
    summary["notices_as_queries"] = {"notices": len(in_ten), "source_in_top_10": int(sum(in_ten.values())), "mean_share_same_legal_basis": float(np.mean(list(shares.values())))}
    return pd.DataFrame(rows), summary


def chat(run: RunManifest, seed: int) -> pd.DataFrame:
    paths = load_config("paths")
    sources = {"phase6": latest_artefact_path(resolve(paths["results"]) / "a3_claims.parquet")}
    for k in ("k5", "k10", "k20", "k30", "h30"):
        sources[k] = latest_artefact_path(resolve(paths["data"]["v2"]) / "a5" / k / "claims.parquet")
    rows = []
    for name, path in sources.items():
        run.add_input(path, setting=name)
        table = pd.read_parquet(path)
        control = table.loc[table["full_text_label"].notna(), "full_text_label"].eq("supported").to_numpy()
        for judge in ("judge_a", "judge_b", "judge_gemini"):
            if judge not in table or table[judge].notna().sum() == 0:
                continue
            d = table[table[judge].notna()]
            per = d.groupby("question_id").agg(n=(judge, "size"), s=(judge, lambda x: (x == "supported").sum()),
                                               f=(judge, lambda x: (x == "not_found").sum()), runs=("run", "nunique") if "run" in d else (judge, lambda x: 1))
            rng, share, count = np.random.default_rng(seed), [], []
            for _ in range(RESAMPLES):
                b = per.iloc[rng.integers(0, len(per), len(per))].sum()
                c = (b["s"] + b["f"] * control[rng.integers(0, len(control), len(control))].mean()) / b["n"]
                share.append(c)
                count.append(b["n"] / b["runs"] * (1 - c))
            t = per.sum()
            point = (t["s"] + t["f"] * control.mean()) / t["n"]
            rows.append({"setting": name, "judge": judge, "questions": len(per), "answers": int(t["runs"]), "claims": int(t["n"]),
                         "re_judged": len(control), "re_judged_supported": int(control.sum()),
                         "supported_corrected": point, "ci_low": np.quantile(share, .025), "ci_high": np.quantile(share, .975),
                         "unsupported_per_answer": t["n"] / t["runs"] * (1 - point),
                         "unsupported_low": np.quantile(count, .025), "unsupported_high": np.quantile(count, .975)})
    return pd.DataFrame(rows)


def claim_audit_kappa(run: RunManifest) -> dict:
    """Cohen's kappa, supported against not supported, of each verifier against the author's audit labels.

    The same rows as scripts/71: the claims of the key that the author marked and the verifier judged.
    """
    from sklearn.metrics import cohen_kappa_score

    from jm_eval.chatbot import metrics as CM
    from jm_eval.chatbot import store

    sheet = resolve(AUDIT_SHEET)
    key_path = latest_artefact_path(store.work_dir() / "claim_audit_key.csv")
    claims = store.load_table("claims.parquet")
    marked = pd.read_excel(sheet, sheet_name="audit")
    run.add_input(sheet)
    run.add_input(key_path)
    marks = {"supported": "supported", "s": "supported", "contradicted": "contradicted", "c": "contradicted",
             "not_found": "not_found", "not found": "not_found", "n": "not_found"}   # as scripts/71 reads them
    table = pd.read_csv(key_path).merge(marked[["audit_id", "hugo_label"]], on="audit_id").merge(claims, on="claim_id")
    table["hugo"] = table["hugo_label"].map(lambda v: marks.get(str(v).strip().lower()))
    table = table[table["hugo"].notna()]
    out = {}
    for rater in ("nli", "judge_a", "judge_b", "judge_gemini"):
        judged = table[table[rater].isin(CM.LABELS)]
        x, y = (judged["hugo"] == "supported").astype(int), (judged[rater] == "supported").astype(int)
        out[rater] = {"claims": int(len(judged)), "same": int((x == y).sum()), "kappa": float(cohen_kappa_score(x, y))}
    return out


def summary_mode_cost(run: RunManifest) -> dict:
    """A5 summary mode at k = 30: the one-off cost of summarising a case set's 30 decisions. The answers that paid for
    the summaries are those whose prompt exceeds SUMMARY_PROMPT_TOKENS (a set's first question, and any question that
    started while the summaries were not yet stored). Their summary cost is their cost less the median cost of the same
    set's answers of the same type that did not summarise; it is averaged within each set, then over the sets."""
    path = latest_artefact_path(resolve(load_config("paths")["data"]["v2"]) / "a5" / "h30" / "answers.parquet")
    run.add_input(path, setting="h30")
    d = pd.read_parquet(path)
    d["pays"] = d["prompt_tokens"] > SUMMARY_PROMPT_TOKENS
    base = d[~d["pays"]].groupby(["set_id", "type"])["cost_usd"].median()
    paying = d[d["pays"]].copy()
    paying["one_off_usd"] = [r.cost_usd - base[(r.set_id, r.type)] for r in paying.itertuples()]
    per_set = paying.groupby("set_id")["one_off_usd"].mean()
    return {"case_sets": int(d["set_id"].nunique()), "answers_paying_for_summaries": int(len(paying)),
            "one_off_usd_per_case_set": float(per_set.mean()), "one_off_usd_by_set": {k: round(float(v), 4) for k, v in per_set.items()},
            "open_answers": int((d["type"] == "open").sum()), "open_answers_including_it": int(paying["type"].eq("open").sum()),
            "prompt_tokens_threshold": SUMMARY_PROMPT_TOKENS}


def map_counts(run: RunManifest) -> dict:
    """A2 (Section 5.2): the nearest neighbours shared, counted directly (not converted from the Jaccard overlap):
    between the served map and the embedding space, and between the five seeds of the served setting. All 2,390
    decisions; the stored projections of scripts/50 and the served coordinates of the frozen corpus."""
    cfg = load_config("a2_map")
    k, spec = cfg["metrics"]["jaccard_k"], cfg["sets"]["v2_full"]
    path = latest_artefact_path(resolve(load_config("paths")["data"]["v2"]) / "a2_projections" / "v2_full.npz")
    run.add_input(path)
    labels = C.load_labels()
    with np.load(path) as z:
        assert z["hashes"].tolist() == labels["acordao_hash"].tolist()
        fits = {key: z[key] for key in z.files if key.startswith(f"{SERVED_SETTING}__")}
    served_xy = np.vstack(C.load_corpus([cfg["frozen"]["column"]])[cfg["frozen"]["column"]].to_numpy())
    space = M.nearest(M.Space(M.cosine_distances(C.method_vectors(spec["method"]))), k)
    served = M.nearest(M.Space(M.euclidean_distances(served_xy)), k)
    near = {key: M.nearest(M.Space(M.euclidean_distances(xy)), k) for key, xy in fits.items()}
    seed_shared = [float((near[a] & near[b]).sum(axis=1).mean()) for a, b in itertools.combinations(sorted(near), 2)]
    return {"k": k, "served_map_vs_space": {"shared_mean": float((served & space).sum(axis=1).mean()),
                                            "jaccard_mean": M.neighbour_jaccard(served, space)},
            "seed_pairs": {"setting": SERVED_SETTING, "pairs": len(seed_shared), "shared_mean": float(np.mean(seed_shared)),
                           "jaccard_mean": float(np.mean([M.neighbour_jaccard(near[a], near[b]) for a, b in itertools.combinations(sorted(near), 2)]))}}


def corpus_facts(run: RunManifest) -> dict:
    """The corpus as evaluated (Section 3.1 and Table 2): decisions, sessions, period and outcomes."""
    labels = C.load_labels()
    corpus = C.load_corpus(["sessao_hash", "sessao_data_inicio"])
    assert corpus["acordao_hash"].tolist() == labels["acordao_hash"].tolist()
    dates = pd.to_datetime(corpus["sessao_data_inicio"], errors="coerce")
    return {"decisions": int(len(labels)), "sessions": int(corpus["sessao_hash"].nunique()),
            "first_session": str(dates.min().date()), "last_session": str(dates.max().date()),
            "outcomes": {k: int(v) for k, v in labels["outcome"].value_counts().items()}}


def drafting(run: RunManifest, seed: int) -> tuple[pd.DataFrame, dict]:
    paths = load_config("paths")
    results, data = resolve(paths["results"]), resolve(paths["data"]["v2"])
    raw, tables, audits = {}, {}, {}
    for version, prefix in (("v2.6", "a4"), ("v2.7", "a4_v27")):
        scores_path = latest_artefact_path(results / f"{prefix}_drafting_scores.csv")
        kinds_path = latest_artefact_path(data / prefix / "fact_kinds.jsonl")
        audit_path = latest_artefact_path(results / f"{prefix}_fact_audit_agreement.csv")
        for p in (scores_path, kinds_path, audit_path):
            run.add_input(p, version=version)
        kinds = [json.loads(line) for line in kinds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        audits[version] = pd.read_csv(audit_path, index_col=0)
        counts = pd.DataFrame([{"notice_id": k["notice_id"], "mode": k["mode"], "run": int(k["run"]),
                                "raw_invented": (k.get("kinds") or []).count("invented")} for k in kinds])
        est = V.invented_per_draft(kinds, V.invented_shares(audits[version]))
        merged = pd.read_csv(scores_path).merge(counts, on=["notice_id", "mode", "run"], how="left").merge(est, on=["notice_id", "mode", "run"], how="left")
        raw[version], tables[version] = merged[~merged["lost"].astype(bool)], V.written(merged)
    previous = pd.read_csv(latest_artefact_path(results / "a4_versions.csv"))
    labels = {r["metric"]: r["label"] for r in previous.to_dict("records") if r["metric"] != "judge_a_rubric_mean"} | NEW_METRICS
    table = V.paired_by_notice(tables["v2.6"], tables["v2.7"], labels)
    table["p_holm"] = stats.holm(table["wilcoxon_p"].to_numpy())
    raw_row = V.paired_by_notice(tables["v2.6"], tables["v2.7"], {"raw_invented": "Passages classified as invented per draft"})
    table = pd.concat([table, raw_row], ignore_index=True)

    summary = {}
    a, b = (tables[v].groupby("notice_id")["raw_invented"].mean() for v in ("v2.6", "v2.7"))
    summary["raw_reduction"] = float(1 - b.mean() / a.mean())
    x, y = (audits[v].loc["invented"] for v in ("v2.6", "v2.7"))
    summary["audited_invented"] = {"v2.6": [int(x["invented"]), int(x.sum())], "v2.7": [int(y["invented"]), int(y.sum())]}
    rng = np.random.default_rng(seed)
    p = rng.beta(x["invented"] + .5, x.sum() - x["invented"] + .5, 200000)
    q = rng.beta(y["invented"] + .5, y.sum() - y["invented"] + .5, 200000)
    summary["estimated_reduction_interval"] = [float(v) for v in np.quantile(1 - (b.mean() * q) / (a.mean() * p), [.025, .975])]
    summary["v2.7_estimate_with_v2.6_share"] = float(b.mean() * x["invented"] / x.sum())
    # [VERIFICAR: ...] markers left for the lawyer (the premise rule and the premise check write them), per written draft
    drafts_dir = data / "a4_v27"
    run.add_input(drafts_dir / "drafts.jsonl", version="v2.7")
    latest = {}
    for line in (drafts_dir / "drafts.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        latest[(d["notice_id"], d["mode"], d["run"])] = d
    markers = pd.DataFrame([{"mode": k[1], "markers": len(VERIFY.findall((drafts_dir / "drafts" / f"{k[0]}_{k[1]}_r{k[2]}.md").read_text(encoding="utf-8")))}
                            for k, d in latest.items() if d["ok"]])
    summary["verify_markers_per_written_draft_v2.7"] = {"all": float(markers["markers"].mean()),
                                                        **{m: float(g.mean()) for m, g in markers.groupby("mode")["markers"]}}
    for version, frame in raw.items():
        wide = frame.groupby(["notice_id", "mode"])["raw_invented"].mean().unstack().dropna()
        tests = {m: wilcoxon(wide["full"], wide[m]) for m in wide if m != "full"}
        holm = dict(zip(tests, stats.holm(np.array([t.pvalue for t in tests.values()]))))
        summary[f"ablation_raw_invented_{version}"] = {
            "notices": len(wide), "friedman_p": float(friedmanchisquare(*[wide[m] for m in wide]).pvalue),
            "difference_to_full": {m: [round(float((wide[m] - wide["full"]).mean()), 3), round(float(holm[m]), 4)] for m in tests}}
    return table, summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    results, seed = resolve(load_config("paths")["results"]), load_config("seeds")["bootstrap"]
    with RunManifest(SCRIPT, results, params={"rrf_k": RRF_K, "resamples": RESAMPLES, "methods": METHODS}, seeds={"bootstrap": seed}) as run:
        a1, summary = retrieval(run, seed)
        intervals = chat(run, seed)
        versions, a4 = drafting(run, seed)
        summary["a4"] = a4
        summary["a5_summary_mode"] = summary_mode_cost(run)
        summary["corpus"] = corpus_facts(run)
        summary["a2_shared_neighbours"] = map_counts(run)
        summary["a3_claim_audit_kappa"] = claim_audit_kappa(run)
        for name, frame, note in (("review_a1_checks.csv", a1, "Revision: retrieval checks (held-out queries, rank fusion, ensemble)"),
                                  ("review_chat_intervals.csv", intervals, "Revision: intervals over questions of the chat's supported share and unsupported claims"),
                                  ("review_a4_versions.csv", versions, "Revision: v2.6 against v2.7 with Mistral rows and Holm correction")):
            path = new_artefact_path(results / name)
            frame.to_csv(path, index=False, float_format="%.6g")
            run.add_output(path, note)
        path = new_artefact_path(results / "review_summary.json")
        path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        run.add_output(path, "Revision: contrasts, rank agreement, notices as queries and drafting estimates")
        run.data["summary"] = summary
        print(json.dumps(summary, indent=1))
        s = a1[(a1["relevance"] == "R-base")].pivot_table(index="method", columns=["scope", "split"], values="nDCG@10")
        print(s.round(3).to_string())
        print(a1[(a1.scope == "comparison_set") & (a1.split == "all")].pivot(index="method", columns="relevance", values="nDCG@10").round(3).to_string())
        print(intervals.round(3).to_string())
        print(versions[["metric", "mean_a", "mean_b", "notices_higher_in_b", "notices_lower_in_b", "wilcoxon_p", "p_holm"]].round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
