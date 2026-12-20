from datetime import date, timedelta
from math import log

import pytest

from author01 import (Bar, Campaign, DECISION, LIMIT, Prefix, book, oracle_results,
                      rank, reduce_money, reference)


@pytest.fixture(scope="module")
def observed():
    return oracle_results()


def test_prefix_masks(observed):
    expected = {
        "t": 31, "t_low_equal": 31, "t_low_below": 27, "t_close_equal": 31,
        "z": 121, "z_escape": 57, "z_width_equal": 121, "z_width_above": 57,
        "z_quarters_equal": 121, "z_lower_miss": 57, "z_upper_miss": 57,
        "z_close_equal": 121, "weighted_only": 17, "unweighted_only": 9,
        "both_equal": 1, "weighted_equal": 9, "flat": 57, "flat_reverse": 57,
        "distance_equal": 31, "distance_above": 0, "distance_zero": 0,
    }
    assert {name: observed["prefix." + name] for name in expected} == expected


def test_boolean_oracles(observed):
    expected = {
        "prefix": {"anchor_equal", "anchor_missing", "missing", "shifted", "zero", "all_zero",
                   "negative", "duplicate", "invalid_ohlc"},
        "ref": {"missing", "zero", "last_down_outside", "low_close_outside",
                "missing_prefix", "next_day_sale", "open_right_edge"},
        "phase": {"open_1820", "open_1830", "div", "open_1850", "expired_next", "pending",
                  "expired_edge", "active", "occupied", "sold_today", "same_open_sale",
                  "intervening_sale", "future_prefix", "same_open_div", "bad_close_retains_open"},
        "ledger": {"tie_early", "tie_ticker", "deduct_on_exit", "carry"},
    }
    assert {f"{group}.{key}" for group, keys in expected.items() for key in keys} == {
        key for key, value in observed.items() if isinstance(value, bool)}
    assert all(value for value in observed.values() if isinstance(value, bool))


def test_reference_vote_anchor_and_cash(observed):
    manual = {
        "a14": 10, "a20": 10, "vbar20": 1, "q0": 54, "anchor": 328 / 3, "vote": 3, "cancel_vote": 0,
        "mask": 121, "buy_minute": 1100, "sell_minute": 610, "fee": .001,
        "gross": log(1.02), "net": log(1.02) - .001,
        "portfolio_pp": 100 * (log(1.02) - .001) / 17, "last_down_anchor": 113,
        "last_down_legacy_level": 96.8, "last_down_vote": 3, "late_sell_minute": 620,
        "late_sell_net": log(1.01) - .001,
    }
    assert {name: observed["ref." + name] for name in manual} == pytest.approx(manual, rel=1e-10, abs=1e-12)


def test_manual_rank_and_part_expectations(observed):
    manual = {"net": 210, "k": 190, "top": 20, "tie_net": 211, "tie_k": 191, "part_net": 4,
              "part_k": 3, "part_top": 1, "full_k": 1, "full_top": 5, "rf_x": .017}
    assert {name: observed["ledger." + name] for name in manual} == pytest.approx(manual, rel=1e-10, abs=1e-12)


def test_money_dividend_units_daily_exposure_and_rate():
    d0 = date(2018, 2, 16)
    d1 = d0 + timedelta(days=3)
    evals = {d0: (DECISION, Prefix("READY", frozenset({"A"})))}
    prepare = Bar(DECISION - 10, 95, 95, 95, 95, 1)
    first = Bar(DECISION, 100, 100, 103, 103, 1)
    gap = Bar(600, 101, 101, 105, 105, 1, dps=1.03)
    exit_ = Bar(610, 102, 102, 102, 102, 1)
    normal = book("AA", {d0: [prepare, first], d1: [gap, exit_]}, "A",
                  start=d0, edge=(d1, 620), evaluations=evals)
    # 13% tax is applied to the synthetic cash DPS divided by the last mark.
    assert normal.dividends == pytest.approx(.0087)
    assert normal.daily[d0] == pytest.approx(log(1.03) - .0005)
    assert normal.daily[d1] == pytest.approx(log(102 / 103) - .0005 + .0087)
    assert normal.exposure == {d0: .5, d1: 1.0}
    assert normal.campaigns[0].net == pytest.approx(log(1.02) - .001 + .0087)
    scaled = book("AA", {d0: [b.normalize(4) for b in (prepare, first)],
                         d1: [b.normalize(4) for b in (gap, exit_)]}, "A",
                  start=d0, edge=(d1, 620), evaluations=evals)
    assert scaled.daily == pytest.approx(normal.daily)
    assert scaled.buys[0].price * 4 == normal.buys[0].price
    assert gap.normalize(4).volume == 4 * gap.volume
    total, _, x, _, _ = reduce_money(normal.daily, normal.campaigns, d0, d1, normal.exposure, {d1: .002})
    assert x == pytest.approx(total - .002)


def test_right_edge_mark_and_invalid_later_close_preserves_purchase():
    day = date(2018, 2, 16)
    evals = {day: (DECISION, Prefix("READY", frozenset({"A"})))}
    price = Bar(DECISION, 100, 99, 110, 110, 1)
    opened = book("AA", {day: [price]}, "A", start=day, edge=(day, DECISION + 10), evaluations=evals)
    broken = book("AA", {day: [Bar(DECISION, 100, 99, 110, 98, 1)]}, "A",
                  start=day, edge=(day, DECISION + 10), evaluations=evals)
    assert opened.campaigns[0].end is None
    assert opened.campaigns[0].net == pytest.approx(log(1.10) - .0005)
    assert broken.error == (day, DECISION + 10)
    assert broken.buys == opened.buys
    assert broken.campaigns[0].net == -.0005
    assert opened.fees == broken.fees == .0005
    assert not opened.sales and not broken.sales


def test_rank_refuses_future_valuation_and_keeps_right_edge_deduction():
    start = date(2018, 12, 31)
    next_year = start + timedelta(days=1)
    campaign = Campaign("AA", (start, 1100), (next_year, 610), 7)
    with pytest.raises(ValueError, match="right-edge"):
        rank([campaign], start, start)
    marked = Campaign("AA", campaign.start, None, 2)
    assert rank([marked], start, start) == ([marked], {start: 2})
    assert rank([campaign], next_year, next_year) == ([], {})


def test_17_synthetic_books_and_separate_ref_non_signalling_controls():
    day = date(2018, 2, 16)
    warm = [Bar(m, 100, 95 if m == 600 else 100, 105 if m == 600 else 100, 100, 1)
            for m in range(600, LIMIT, 10)]
    prior = [day - timedelta(days=i) for i in range(1, 45)
             if (day - timedelta(days=i)).weekday() < 5][:26]
    active = [Bar(m, p, p, p, p, 3 if m == 660 else 1)
              for m in range(600, LIMIT, 10)
              for p in (100 if m < 660 else 110 if m == 660 else 110.5,)]
    panels = [{**dict.fromkeys(prior, warm), day: active if n == 0 else warm} for n in range(17)]
    ledgers = [book(f"S{n:02}", panel, "REF", start=day, edge=(day, LIMIT))
               for n, panel in enumerate(panels)]
    assert reference([warm] * 26, warm).status == "rejected"
    assert sum(len(ledger.buys) for ledger in ledgers) == 1
    assert ledgers[0].buys[0].minute == DECISION
    assert sum(ledger.fees for ledger in ledgers) / 17 == pytest.approx(.0005 / 17)


def test_overlap_after_purchase_is_a_terminal_error():
    day = date(2018, 2, 16)
    evals = {day: (DECISION, Prefix("READY", frozenset({"A"})))}
    bars = [Bar(m, 100, 100, 100, 100, 1) for m in (DECISION, DECISION + 5)]
    result = book("AA", {day: bars}, "A", start=day, edge=(day, LIMIT), evaluations=evals)
    assert result.error == (day, DECISION + 5)
    assert len(result.buys) == 1
    assert result.fees == .0005
