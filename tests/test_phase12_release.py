"""Phase 12 (release for the IP&M manuscript): number trace, assets, A4 corrections, review checks, usefulness pool."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from jm_eval import paper as P
from jm_eval.drafting import notices as N

ROOT = Path(__file__).resolve().parents[1]


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


records = _load("results_and_quotes_12", "98_results_and_quotes.py")
assets = _load("paper_assets_12", "99_build_paper_assets.py")
review = _load("review_checks_12", "100_review_checks.py")
usefulness = _load("usefulness_pool_12", "101_usefulness_pool.py")
freeze = _load("freeze_notices_12", "82_a4_freeze_notices.py")


# ------------------------------------------------------------------------------------------- number trace

def test_counts_spelled_out_and_dotted_keys():
    F = records.FMT
    assert F.format("{0:w} of {1:d}; {2:W}", 7, 17, 3) == "seven of 17; Three"
    doc = {"prices": {"gemini-3.7-flash": {"input": 0.75}}, "a": [{"b": 2}], "acts": {"x": 1, "y": 2}}
    assert records._json_get(doc, "prices.gemini-3.7-flash.input") == 0.75     # a key may hold dots
    assert records._json_get(doc, "a.0.b") == 2 and records._json_get(doc, "len:acts") == 2
    with pytest.raises(KeyError):
        records._json_get(doc, "prices.other")


def test_a_claim_in_words_is_checked_on_the_values(tmp_path):
    path = tmp_path / "t.csv"
    pd.DataFrame({"k": ["a"], "p": [0.17]}).to_csv(path, index=False)
    S = P.Sources({"sources": {"t": str(path)}})
    cfg = {"sections": [{"title": "S", "claim": "c", "numbers": [
        {"id": "ok", "text": "not significant", "printed": "not significant", "source": "t", "where": {"k": "a"},
         "value": "p", "fmt": "p = {0:.2f}", "check": "x[0] >= 0.05"},
        {"id": "bad", "text": "significant", "printed": "significant", "source": "t", "where": {"k": "a"},
         "value": "p", "fmt": "p = {0:.2f}", "check": "x[0] < 0.05"}]}]}
    text, audit = records.build_results(S, cfg, {})
    assert audit["match"] == 1 and audit["differs"] == 1 and "`bad`" in text.split("## Differences")[1]


def test_failing_selectors_are_listed_together(tmp_path):
    path = tmp_path / "t.csv"
    pd.DataFrame({"k": ["a"], "v": [1]}).to_csv(path, index=False)
    S = P.Sources({"sources": {"t": str(path)}})
    cfg = {"sections": [{"title": "S", "claim": "c", "numbers": [
        {"id": "x1", "text": "", "printed": "1", "source": "t", "where": {"k": "zz"}, "value": "v", "fmt": "{0}"},
        {"id": "x2", "text": "", "printed": "1", "source": "t", "where": {"k": "a"}, "value": "nope", "fmt": "{0}"}]}]}
    with pytest.raises(SystemExit, match="x1.*\n.*x2"):
        records.build_results(S, cfg, {})


def test_a_source_pinned_on_purpose_to_an_earlier_version(tmp_path):
    for name in ("x_2.csv", "x_3.csv"):
        (tmp_path / name).write_text("a\n1\n")
    s = P.Sources({"sources": {"old": str(tmp_path / "x_2.csv")}, "earlier_versions": {"old": "why"}})
    assert s.check() == []


# ------------------------------------------------------------------------------------------- assets

def test_figure_2_draws_panel_b_only_with_the_assistants_placement(tmp_path):
    import matplotlib.pyplot as plt
    from jm_eval.io import load_config
    cfg = load_config("paper_assets")
    cfg["sources"]["fig2_example"] = str(tmp_path / "absent.json")
    S = P.Sources(cfg)
    fig = assets.FIGURES["Figure_2"][0](S, "Figure_2")
    assert len(fig.axes) == 1                                    # panel (a) only while the placement file is absent
    plt.close(fig)
    hashes = S.text("map_hashes").split()[:10]
    example = tmp_path / "fig2_example.json"
    example.write_text(json.dumps({"notice_xy": [5.0, 5.0], "preselected": hashes, "region": [0, 10, 0, 10]}))
    cfg["sources"]["fig2_example"] = str(example)
    fig = assets.FIGURES["Figure_2"][0](P.Sources(cfg), "Figure_2")
    assert len(fig.axes) == 2
    plt.close(fig)


def test_docx_tables_read_accepted_text_only(tmp_path):
    import zipfile
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    xml = (f'<w:document xmlns:w="{w}"><w:body><w:tbl><w:tr><w:tc><w:p><w:r><w:t>0.</w:t></w:r>'
           f'<w:del><w:r><w:delText>72</w:delText></w:r></w:del><w:ins><w:r><w:t>75</w:t></w:r></w:ins></w:p></w:tc>'
           f'<w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p><w:p><w:r><w:t>b</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>')
    path = tmp_path / "m.docx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", xml)
    assert assets.docx_tables(path) == [[["0.75", "a\nb"]]]
    text, n = assets.compare_tables({"Table_1": pd.DataFrame(columns=["0.75", "a\nb"])}, path)
    assert n == 0                                                # a line break in a cell compares equal
    text, n = assets.compare_tables({"Table_1": pd.DataFrame(columns=["0.72", "a\nb"])}, path)
    assert n == 1 and "printed '0.75', files give '0.72'" in text


# ------------------------------------------------------------------------------------------- A4 corrections

def test_evaluation_corrections_replace_and_add():
    notices = [{"notice_id": "N01", "arguments": ["a", "b"], "accepted": [2]}, {"notice_id": "N02", "arguments": ["c"], "accepted": None}]
    out = N.apply_evaluation_corrections(notices, [{"notice": "N01", "accepted": [], "reason": "r"},
                                                   {"notice": "N02", "add_arguments": ["d"], "reason": "s"}])
    by = {r["notice_id"]: r for r in out}
    assert by["N01"]["accepted"] == [] and by["N02"]["arguments"] == ["c", "d"]
    assert notices[0]["accepted"] == [2]                         # the frozen rows are not changed in place
    assert by["N01"]["evaluation_corrections"]


def test_the_evaluated_notices_are_the_frozen_ones_with_the_corrections():
    cfg = N.settings()
    frozen, evaluated = N.load_frozen(cfg), N.load_evaluated(cfg)
    assert [r["notice_id"] for r in frozen] == [r["notice_id"] for r in evaluated]
    changed = {r["notice_id"] for r, f in zip(evaluated, frozen) if r["accepted"] != f["accepted"]}
    assert changed == {c["notice"] for c in cfg["evaluation_corrections"] if "accepted" in c}
    granted = [r for r in evaluated if r["accepted"]]
    assert len(granted) == 7


def test_the_freeze_record_lists_the_final_review_and_the_same_file():
    from jm_eval.io import latest_artefact_path, resolve
    rec = json.loads(latest_artefact_path(resolve(N.settings()["freeze"]["record"])).read_text())
    assert rec["reviews"] == freeze.CURRENT_REVIEWS and "results/a4_notices_review_4.xlsx" in rec["replaced_reviews"]
    assert "LLM" in rec["replaced_reviews"]["results/a4_notices_review_4.xlsx"]


# ------------------------------------------------------------------------------------------- scripts 100 and 101

def test_verify_markers_are_counted_as_the_development_round_counts_them():
    text = "a [VERIFICAR: data de juntada] b [VERIFICAR: valor] c [VERIFICAR sem dois-pontos]"
    assert len(review.VERIFY.findall(text)) == 2


def test_the_claim_audit_kappa_uses_the_rows_of_the_audit():
    class Run:
        def add_input(self, path):
            pass
    kappa = review.claim_audit_kappa(Run())
    audit = pd.read_csv(ROOT / "results" / "a3_claim_audit.csv").set_index("rater")
    for rater, k in kappa.items():
        assert k["claims"] == audit.loc[rater, "claims"] and k["same"] == audit.loc[rater, "same_supported_or_not"]
    assert round(kappa["judge_a"]["kappa"], 2) == 0.62


def test_the_usefulness_sheet_is_blind_and_matches_its_key():
    from jm_eval.io import latest_artefact_path, load_config, resolve
    paths = load_config("paths")
    sheet = pd.read_excel(latest_artefact_path(resolve(paths["results"]) / "a1_usefulness_pool.xlsx"), sheet_name="mark")
    key = pd.read_csv(latest_artefact_path(resolve(paths["data"]["v2"]) / "a1_usefulness" / "key.csv"))
    assert sorted(sheet["pair"]) == sorted(key["pair"])
    leaked = [c for c in sheet.columns if c.startswith("rank_") or c in ("method", "R-base", "R-cat", "R-prov", "R-base-relaxed")]
    assert not leaked
    assert key["query"].nunique() == usefulness.QUERIES
