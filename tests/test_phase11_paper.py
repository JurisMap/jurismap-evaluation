"""Phase 11: the v2.6/v2.7 comparison, the paper's assets, and the records of numbers and quotations."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from jm_eval import paper as P
from jm_eval.drafting import compare as V

ROOT = Path(__file__).resolve().parents[1]


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


records = _load("results_and_quotes", "98_results_and_quotes.py")
assets = _load("paper_assets", "99_build_paper_assets.py")


# ------------------------------------------------------------------------------------------- formats

def test_rounding_is_half_up_on_the_written_value():
    assert P.f(6.25, 1) == "6.3"            # binary 6.25 is exact; banker's rounding would give 6.2
    assert P.f(0.0405, 3) == "0.041"        # 0.0405 is below the half in binary; the written value is not
    assert P.signed(-0.0185, 3) == "−0.019"
    assert P.f(-0.75, 2) == "−0.75"
    assert P.interval(-0.253, -0.1666, 3) == "−0.253 to −0.167"
    assert P.pval(0.00009) == "< 0.001" and P.pval(0.0414) == "0.041"
    assert P.pct(0.4849, 1) == "48.5%" and P.pct(0.691, 0) == "69%"
    assert P.usd(0.18276, 2) == "$0.18"


def test_family_base_and_stale_pins(tmp_path):
    for name in ("x_2.csv", "x_3.csv"):
        (tmp_path / name).write_text("a\n1\n")
    assert P.family_base(tmp_path / "x_2.csv") == tmp_path / "x.csv"
    s = P.Sources({"sources": {"old": str(tmp_path / "x_2.csv"), "new": str(tmp_path / "x_3.csv"),
                               "gone": str(tmp_path / "y.csv")}})
    problems = s.check()
    assert any(p.startswith("old:") and "newer" in p for p in problems)
    assert any(p.startswith("gone:") and "does not exist" in p for p in problems)
    assert not any(p.startswith("new:") for p in problems)


# --------------------------------------------------------------------------------- version comparison

def test_invented_per_draft_uses_the_audited_shares():
    confusion = pd.DataFrame({"invented": [7, 0, 0, 1], "assertion": [4, 13, 0, 5], "procedural": [0, 0, 12, 0],
                              "in_notice": [2, 0, 0, 6]}, index=V.FACT_KINDS)
    shares = V.invented_shares(confusion)
    assert shares["invented"] == pytest.approx(7 / 13) and shares["assertion"] == 0 and shares["in_notice"] == pytest.approx(1 / 12)
    est = V.invented_per_draft([{"notice_id": "N01", "mode": "full", "run": 1,
                                 "kinds": ["invented", "invented", "assertion", "in_notice"]}], shares)
    assert est["estimated_invented"].iloc[0] == pytest.approx(2 * 7 / 13 + 1 / 12)


def test_paired_by_notice_averages_per_notice_and_drops_lost_and_leaked():
    a = pd.DataFrame({"notice_id": ["N1", "N1", "N2", "N3", "N3"], "lost": [False, False, False, False, True],
                      "leaked": [False, True, False, False, False], "x": [1.0, 9.0, 2.0, 3.0, 99.0]})
    b = pd.DataFrame({"notice_id": ["N1", "N2", "N3"], "lost": [False] * 3, "leaked": [False] * 3, "x": [2.0, 4.0, 6.0]})
    out = V.paired_by_notice(V.written(a), V.written(b), {"x": "x"}).iloc[0]
    assert out["notices"] == 3 and out["mean_a"] == pytest.approx(2.0) and out["mean_b"] == pytest.approx(4.0)
    assert out["notices_higher_in_b"] == 3 and out["wilcoxon_p"] == pytest.approx(0.25)   # exact test, n = 3


# ------------------------------------------------------------------------------------------- numbers

def test_number_formatter_specs():
    F = records.FMT
    assert F.format("{0:.3f} ({1:.3f} to {2:.3f})", 0.403154, 0.382278, 0.424485) == "0.403 (0.382 to 0.424)"
    assert F.format("{0:+.3f}, p {1:p}", 0.0431, 0.0004) == "+0.043, p < 0.001"
    assert F.format("{0:%1} {1:usd} {2:d} {3:,.0f}", 0.6906, 0.0589, 23.6, 1463.0) == "69.1% $0.059 24 1,463"


def test_selectors_need_exactly_one_row_unless_aggregated(tmp_path):
    path = tmp_path / "t.csv"
    pd.DataFrame({"k": ["a", "a", "b"], "flag": [True, False, False], "v": [1.0, 2.0, 5.0], "r": [None, "x", "x"]}).to_csv(path, index=False)
    S = P.Sources({"sources": {"t": str(path)}})
    raw, shown, _ = records.evaluate({"id": "n1", "source": "t", "where": {"k": "b"}, "value": "v", "fmt": "{0:.1f}"}, S, {})
    assert shown == "5.0"
    raw, shown, _ = records.evaluate({"id": "n2", "source": "t", "where": {"r": None}, "value": "v", "fmt": "{0:.0f}"}, S, {})
    assert shown == "1"                                         # null matches an empty cell
    raw, shown, _ = records.evaluate({"id": "n3", "source": "t", "where": {"flag": False}, "agg": "sum", "value": "v", "fmt": "{0:d}"}, S, {})
    assert shown == "7"                                         # booleans match case-insensitively
    with pytest.raises(ValueError, match="2 rows"):
        records.evaluate({"id": "n4", "source": "t", "where": {"k": "a"}, "value": "v", "fmt": "{0}"}, S, {})
    raw, shown, _ = records.evaluate({"id": "n5", "expr": "v['n1'] * 2", "fmt": "{0:.0f}"}, S, {"n1": 5.0})
    assert shown == "10"


def test_every_number_of_the_config_resolves():
    """The real config against the real results: every number has a source, and the run lists its differences."""
    from jm_eval.io import load_config
    text, audit = records.build_results(P.Sources(), load_config("paper_numbers"), {})
    assert audit["numbers"] > 200 and audit["no_source"] == [] and "**" in text


# ------------------------------------------------------------------------------------------- quotes

def test_box1_quotations_occur_verbatim_in_their_sources():
    from jm_eval.io import load_config
    quotes, inputs = records.quotes_paper(load_config("paper_quotes"))
    assert len(quotes) == 4 and len(inputs) == 4
    assert all(not q["reviewed"] and q["translation_en"] for q in quotes)     # unreviewed until the author marks them


def test_a_quotation_that_is_not_verbatim_stops(tmp_path):
    src = tmp_path / "n.jsonl"
    src.write_text('{"notice_id": "N1", "notice": "texto original do auto"}\n', encoding="utf-8")
    cfg = {"quotes": [{"id": "Q", "label": "x", "record_note": "", "original_pt": "texto alterado", "translation_en": "t",
                       "translation_by": "draft", "source": {"file": str(src), "record": {"notice_id": "N1"}, "field": "notice"}}]}
    with pytest.raises(ValueError, match="verbatim"):
        records.quotes_paper(cfg)


def test_review_marks_apply_only_to_an_unchanged_original(tmp_path):
    quotes = [{"quote_id": "Q1", "original_pt": "um", "translation_en": "one", "translation_by": "draft", "reviewed": False},
              {"quote_id": "Q2", "original_pt": "dois (novo)", "translation_en": "two", "translation_by": "draft", "reviewed": False}]
    sheet = tmp_path / "quotes_review.xlsx"
    pd.DataFrame({"quote_id": ["Q1", "Q2"], "original_pt": ["um", "dois"], "reviewed": [1, 1],
                  "translation_en_reviewed": ["one (reviewed)", None]}).to_excel(sheet, index=False)
    assert records.apply_review(quotes, sheet) == 1
    assert quotes[0]["reviewed"] and quotes[0]["translation_en"] == "one (reviewed)"
    assert not quotes[1]["reviewed"]


# ------------------------------------------------------------------------------------------- assets

@pytest.mark.parametrize("name", sorted(assets.TABLES))
def test_every_table_builds_from_results(name):
    S = P.Sources()
    table = assets.TABLES[name][0](S, name)
    assert len(table) > 0 and not table.columns.duplicated().any()
    if name not in ("Table_1",):                                # Table 1 is text
        assert S.used[name]                                     # every other table names its sources


@pytest.mark.parametrize("name", sorted(assets.FIGURES))
def test_every_figure_draws(name):
    import matplotlib.pyplot as plt
    fig = assets.FIGURES[name][0](P.Sources(), name)
    assert fig.axes
    plt.close(fig)
