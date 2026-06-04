"""tests/test_score.py — Unit tests for eval/score.py"""
import pytest
from eval.score import (
    aggregate_scores,
    cord_to_schema,
    format_pred_for_scoring,
    holdout_split,
    score_receipt,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_gt(store="Tesco", branch="", date="2025-01-15", currency="GBP",
             total=10.50, items=None):
    if items is None:
        items = [
            {"line_number": 1, "name": "Whole Milk 2pt", "quantity": 1, "unit": "each", "total": 1.45},
            {"line_number": 2, "name": "Sourdough Bread", "quantity": 1, "unit": "each", "total": 2.79},
        ]
    return {
        "store": {"name": store, "branch": branch},
        "date": date,
        "currency": currency,
        "total": total,
        "items": items,
    }


def _make_pred(**kwargs):
    base = _make_gt()
    base.update(kwargs)
    return base


# ---------------------------------------------------------------------------
# score_receipt — perfect prediction
# ---------------------------------------------------------------------------

def test_perfect_match():
    gt   = _make_gt()
    pred = _make_gt()
    r = score_receipt(pred, gt)
    assert r["store_match"]     is True
    assert r["date_exact"]      is True
    assert r["currency_exact"]  is True
    assert r["total_within"]    is True
    assert r["items_recall"]    == 1.0
    assert r["items_precision"] == 1.0
    assert r["items_f1"]        == 1.0


# ---------------------------------------------------------------------------
# store mismatch but items correct
# ---------------------------------------------------------------------------

def test_wrong_store_right_items():
    gt   = _make_gt(store="Tesco")
    pred = _make_gt(store="Sainsburys Local")
    r = score_receipt(pred, gt)
    assert r["store_match"]  is False
    assert r["items_recall"] == 1.0


# ---------------------------------------------------------------------------
# missing item — recall should be 0.5
# ---------------------------------------------------------------------------

def test_missing_item_recall():
    gt_items = [
        {"line_number": 1, "name": "Whole Milk 2pt",  "quantity": 1, "unit": "each", "total": 1.45},
        {"line_number": 2, "name": "Sourdough Bread", "quantity": 1, "unit": "each", "total": 2.79},
    ]
    pred_items = [
        {"line_number": 1, "name": "Whole Milk 2pt",  "quantity": 1, "unit": "each", "total": 1.45},
    ]
    gt   = _make_gt(items=gt_items)
    pred = _make_gt(items=pred_items)
    r = score_receipt(pred, gt)
    assert r["items_recall"]    == pytest.approx(0.5)
    assert r["items_precision"] == pytest.approx(1.0)
    assert r["n_items_gt"]   == 2
    assert r["n_items_pred"] == 1


# ---------------------------------------------------------------------------
# extra item — precision should be 0.5
# ---------------------------------------------------------------------------

def test_extra_item_precision():
    gt_items = [
        {"line_number": 1, "name": "Whole Milk 2pt", "quantity": 1, "unit": "each", "total": 1.45},
    ]
    pred_items = [
        {"line_number": 1, "name": "Whole Milk 2pt",  "quantity": 1, "unit": "each", "total": 1.45},
        {"line_number": 2, "name": "Sourdough Bread", "quantity": 1, "unit": "each", "total": 2.79},
    ]
    gt   = _make_gt(items=gt_items)
    pred = _make_gt(items=pred_items)
    r = score_receipt(pred, gt)
    assert r["items_precision"] == pytest.approx(0.5)
    assert r["items_recall"]    == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# format_pred_for_scoring — currency symbol + thousands separator
# ---------------------------------------------------------------------------

def test_parse_currency_symbol():
    raw = {
        "store": {"name": "Test"},
        "date": "2025-01-01",
        "currency": "PKR",
        "total": "Rs 1,234.56",
        "items": [],
    }
    norm = format_pred_for_scoring(raw)
    assert norm["total"] == pytest.approx(1234.56)


def test_parse_thousands_separator():
    raw = {
        "store": {"name": "Test"},
        "date": "2025-01-01",
        "currency": "PKR",
        "total": "1,234",
        "items": [],
    }
    norm = format_pred_for_scoring(raw)
    assert norm["total"] == pytest.approx(1234.0)


def test_error_field_returns_failed():
    raw = {"_error": "model timeout", "store": {"name": "X"}, "total": 5.0}
    norm = format_pred_for_scoring(raw)
    assert norm["_failed"] is True
    assert norm["items"] == []
    assert norm["total"] == 0.0


# ---------------------------------------------------------------------------
# cord_to_schema — pre-converted CORD record (schema-shaped)
# ---------------------------------------------------------------------------

def test_cord_to_schema_preconverted():
    cord = {
        "store": {"name": "BALI RESTO"},
        "date": "1970-01-01",  # sentinel — should be set to None
        "items": [
            {"line_number": 1, "name": "Nasi Campur", "quantity": 1.0, "unit": "each", "total": 75000.0},
            {"line_number": 2, "name": "Ice Tea",      "quantity": 1.0, "unit": "each", "total": 18000.0},
        ],
        "total": 93000.0,
        "currency": "KRW",
        "subtotal": 90000.0,
    }
    out = cord_to_schema(cord)
    assert out is not None
    assert len(out["items"]) == 2
    assert out["currency"]   == "KRW"
    assert out["total"]      == 93000.0
    assert out["date"]       is None  # sentinel replaced


# ---------------------------------------------------------------------------
# cord_to_schema — raw valid_line CORD shape
# ---------------------------------------------------------------------------

def test_cord_to_schema_raw_valid_line():
    cord = {
        "valid_line": [
            {"words": [{"text": "HANARO"}, {"text": "MART"}], "category": "store.name", "line_idx": 0},
            {"words": [{"text": "감자"}], "category": "menu.nm",    "line_idx": 1},
            {"words": [{"text": "3500"}], "category": "menu.price", "line_idx": 1},
            {"words": [{"text": "2"}],    "category": "menu.cnt",   "line_idx": 1},
            {"words": [{"text": "계란"}], "category": "menu.nm",    "line_idx": 2},
            {"words": [{"text": "4200"}], "category": "menu.price", "line_idx": 2},
            {"words": [{"text": "15400"}],"category": "total.total_price", "line_idx": 3},
        ]
    }
    out = cord_to_schema(cord)
    assert out is not None
    assert out["store"]["name"] == "HANARO MART"
    assert out["currency"] == "KRW"
    assert len(out["items"]) == 2
    assert out["items"][0]["name"]  == "감자"
    assert out["items"][0]["total"] == 3500.0
    assert out["items"][0]["quantity"] == 2.0
    assert out["total"] == 15400.0


# ---------------------------------------------------------------------------
# holdout_split
# ---------------------------------------------------------------------------

def test_holdout_split_deterministic():
    anns = [{"id": i} for i in range(10)]
    train1, test1 = holdout_split(anns, test_size=4, seed=42)
    train2, test2 = holdout_split(anns, test_size=4, seed=42)
    assert train1 == train2
    assert test1  == test2
    assert len(test1)  == 4
    assert len(train1) == 6
    # No overlap
    assert set(test1).isdisjoint(set(train1))


def test_holdout_split_assertion():
    with pytest.raises(AssertionError):
        holdout_split([{"id": 0}, {"id": 1}], test_size=2)


# ---------------------------------------------------------------------------
# aggregate_scores
# ---------------------------------------------------------------------------

def test_aggregate_scores_basic():
    scores = [
        {"store_match": True,  "branch_match": True,  "date_exact": True,
         "currency_exact": True,  "total_within": True,
         "items_recall": 1.0, "items_precision": 1.0, "items_f1": 1.0,
         "n_items_pred": 2, "n_items_gt": 2, "_matched_pairs": []},
        {"store_match": False, "branch_match": True,  "date_exact": False,
         "currency_exact": True,  "total_within": True,
         "items_recall": 0.5, "items_precision": 1.0, "items_f1": 0.667,
         "n_items_pred": 1, "n_items_gt": 2, "_matched_pairs": []},
    ]
    agg = aggregate_scores(scores)
    assert agg["n"] == 2
    assert agg["store_match_rate"]    == pytest.approx(0.5)
    assert agg["date_exact_rate"]     == pytest.approx(0.5)
    assert agg["currency_exact_rate"] == pytest.approx(1.0)
    assert agg["items_f1_mean"]       == pytest.approx((1.0 + 0.667) / 2, abs=1e-3)
    # overall_f1 is average of 5 pillars
    expected_overall = (0.5 + 0.5 + 1.0 + 1.0 + (1.0 + 0.667) / 2) / 5
    assert agg["overall_f1"] == pytest.approx(expected_overall, abs=1e-3)


def test_aggregate_with_latency():
    scores = [
        {**s, "_latency_ms": ms}
        for s, ms in [
            ({"store_match": True, "branch_match": True, "date_exact": True,
              "currency_exact": True, "total_within": True,
              "items_recall": 1.0, "items_precision": 1.0, "items_f1": 1.0,
              "n_items_pred": 1, "n_items_gt": 1, "_matched_pairs": []}, 100),
            ({"store_match": True, "branch_match": True, "date_exact": True,
              "currency_exact": True, "total_within": True,
              "items_recall": 1.0, "items_precision": 1.0, "items_f1": 1.0,
              "n_items_pred": 1, "n_items_gt": 1, "_matched_pairs": []}, 300),
        ]
    ]
    agg = aggregate_scores(scores)
    assert agg["latency_mean_ms"] == pytest.approx(200.0)
    assert agg["latency_p50_ms"]  == pytest.approx(200.0)
