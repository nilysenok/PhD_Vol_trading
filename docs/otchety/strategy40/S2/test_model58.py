from dataclasses import replace
from math import sqrt

import pytest

from model58 import (DEADLINE, FEE, T0, T1, T2, T3, Bar, Session, Settings,
                     diagnose_gaps, make_order, passive_diagnostic, simulate)

DAY = 61
END = 950
SLOTS = (T0, T1, T2, T3, 640, 650, 660, DEADLINE, 880, END)


def bar(opening=100, closing=100, **kw):
    return Bar(open=opening, close=closing, turnover=1_000_000,
               turnover_verified=True, **kw)


def session(day, ticker="AAA", t0=96, changes=None, **kw):
    bars = {slot: bar() for slot in SLOTS}
    bars[T0] = bar(100, t0)
    if changes:
        for slot, item in changes.items():
            if item is None:
                bars.pop(slot, None)
            else:
                bars[slot] = item
    defaults = dict(slots=SLOTS, last_slot=END, corporate_safe=True,
                    corporate_source="fixture", units_verified=True, lot=10,
                    source_available=True)
    return Session(day, ticker, bars=bars, **(defaults | kw))


def history(ticker="AAA", *, flat=False):
    return [session(i, ticker, t0=100 if flat else (99 if i % 2 else 101))
            for i in range(DAY)]


def run(event, *, hist=None, cfg=Settings(trade_from=DAY)):
    return simulate((history() if hist is None else hist) + [event], cfg)


def slots(result):
    return [(fill.slot, fill.side, fill.reason) for fill in result.fills]


def test_exact_notional_fees_target_and_touch_when_high_equal():
    q = sqrt(9600)
    event = session(DAY, changes={T1: bar(96, 100, high=q), T2: bar(99, 99),
                                  T3: bar(99, 99)})
    results = run(event)
    a, touch = results["A"], results["Aкасание"]
    assert a.orders == touch.orders
    assert a.orders[0].limit == 100_000
    assert a.orders[0].decision == a.orders[0].expected_open == T1
    assert slots(a) == [(T1, "buy", "modeled_open"), (T3, "sell", "target")]
    assert slots(touch) == [(T1, "buy", "modeled_open"), (T1, "sell", "touch")]
    buy, sell = a.fills
    assert buy.quantity == sell.quantity == 1040
    assert buy.price == pytest.approx(96 * 1.0002)
    assert sell.price == pytest.approx(99 * .9998)
    for fill in a.fills:
        assert fill.commission == pytest.approx(fill.nominal * FEE)
    assert a.daily[DAY] == pytest.approx(sell.nominal - buy.nominal - buy.commission - sell.commission)
    assert touch.fills[-1].price == pytest.approx(q * .9998)


@pytest.mark.parametrize("opening", [sqrt(9600), 102])
def test_target_crossed_at_open_neither_cancels_buys_nor_adds_touch(opening):
    event = session(DAY, changes={T1: bar(opening, 100, high=110)})
    result = run(event)
    for arm in ("A", "Aкасание", "C"):
        assert result[arm].fills[0].side == "buy"
        assert result[arm].fills[-1].reason == "target"
        assert (DAY, "AAA") in result[arm].crossed_before_entry


@pytest.mark.parametrize("opening,close,expected_b,expected_delay", [
    (94, 95, False, True), (97.5, 97, True, True),
    (95, 96, False, True), (95, sqrt(9600), False, False), (96, 99, False, False)])
def test_b_frozen_residual_and_strict_boundaries(opening, close, expected_b, expected_delay):
    result = run(session(DAY, changes={T1: bar(opening, close)}))
    assert bool(result["B"].orders) is expected_b
    assert bool(result["Bзадержка"].orders) is expected_delay
    for arm in ("B", "Bзадержка"):
        for order in result[arm].orders:
            assert order.decision == order.expected_open == T2


@pytest.mark.parametrize("changes,exit_reason,exit_slot", [
    ({T2: bar(96, 96), T3: bar(96, 95), 640: bar(98, 100)}, "pressure", 640),
    ({T2: bar(96, 96), T3: None, 640: bar(96, 95)}, "target", 660),
    ({T2: bar(96, 96), T3: bar(96, 97), 640: bar(96, 95)}, "target", 660),
    ({T2: bar(96, 96), T3: bar(96, 95, full=False), 640: bar(96, 95)}, "target", 660),
])
def test_c_consecutive_complete_closes_after_entry(changes, exit_reason, exit_slot):
    c = run(session(DAY, changes=changes))["C"]
    assert (c.fills[-1].reason, c.fills[-1].slot) == (exit_reason, exit_slot)


def test_delay_stress_and_missing_ordinary_exit_keep_order():
    cfg = Settings(delay=True, adverse_bp=7, fill=0.5, trade_from=DAY)
    event = session(DAY, changes={T1: bar(97, 97), T2: bar(96, 96),
                                  T3: bar(96, 100), 650: None})
    result = run(event, cfg=cfg)
    assert slots(result["A"]) == [(T2, "buy", "modeled_open"), (660, "sell", "target")]
    assert result["A"].orders[0].limit == 100_000
    assert result["A"].fills[0].quantity == 520
    assert result["B"].orders[0].decision == T2
    assert result["B"].fills[0].slot == T3


@pytest.mark.parametrize("changes,arm,reason", [
    ({T0: None}, "A", "t0_unavailable"), ({T1: None}, "A", "entry_open_unavailable"),
    ({T1: bar(96, 97, close_available=False)}, "B", "t1_unavailable"),
    ({T1: bar(96, 97), T2: None}, "B", "entry_open_unavailable"),
    ({T1: bar(96, 97), T2: bar(96, 97, open_available=False)}, "Bзадержка",
     "entry_open_unavailable"),
])
def test_missing_input_or_execution_stays_on_calendar(changes, arm, reason):
    result = run(session(DAY, changes=changes))[arm]
    assert result.reasons[DAY, "AAA"] == reason
    assert result.daily[DAY] == 0
    assert bool(result.orders) == (reason == "entry_open_unavailable")


@pytest.mark.parametrize("kwargs,expected", [
    ({"corporate_safe": None}, "corporate_calendar"), ({"corporate_safe": False}, "corporate_calendar"),
    ({"units_verified": False}, "price_units"), ({"source_available": False}, "source_unavailable"),
    ({"lot": None}, "lot_unavailable"), ({"lot": 100_000}, "zero_quantity"),
    ({"slots": SLOTS[:7], "last_slot": 660}, "deadline_not_scheduled"),
    ({"t0": 103}, "nonnegative_gap"),
])
def test_primary_refusals_and_positive_gap_does_not_short(kwargs, expected):
    result = run(session(DAY, **kwargs))["A"]
    assert result.reasons[DAY, "AAA"] == expected
    assert not result.fills and result.daily[DAY] == 0


def test_zero_mad_and_exact_cutoff():
    assert run(session(DAY), hist=history(flat=True))["A"].reasons[DAY, "AAA"] == "mad_zero"
    current = session(121)
    samples = [(i, -0.01 if i % 2 else 0.01) for i in range(60, 120)]
    threshold = -2 * 1.4826 * 0.01
    args = (samples, [], "A", Settings(), True, 1)
    assert make_order(current, (100, 97, threshold), *args)[1] == "signal_threshold"
    assert make_order(current, (100, 97, threshold - 1e-10), *args)[0] is not None
    expired = [(i - 61, value) for i, value in samples]
    assert make_order(current, (100, 97, -.1), expired, *args[1:])[1] == "mad_history"


def test_turnover_uses_same_execution_slot_only_and_ignores_current():
    hist = history()
    for i in range(21, DAY):
        hist[i] = replace(hist[i], bars=hist[i].bars | {T1: Bar(open=96, close=96)})
    result = run(session(DAY, changes={T1: bar(1, 100)}), hist=hist)["A"]
    assert result.reasons[DAY, "AAA"] == "turnover_history"


def test_nontrading_row_differs_from_expected_session_with_missing_close():
    hist = [session(-1)] + history()
    event = session(DAY)
    hist[-1] = replace(hist[-1], bars=hist[-1].bars | {END: Bar(full=False)})
    assert run(event, hist=hist)["A"].reasons[DAY, "AAA"] == "reference_unavailable"
    hist[-1] = replace(hist[-1], trading=False)
    assert run(event, hist=hist)["A"].orders


def test_two_reserves_and_future_prices_do_not_change_orders():
    cfg = Settings(capital=1_000_000, trade_from=DAY)
    first, second = session(DAY), session(DAY, "BBB")
    hist = history() + history("BBB")
    base = simulate(hist + [second, first], cfg)["A"]
    changed = replace(first, bars=first.bars | {T1: bar(10000, 50, high=20000)})
    revised = simulate(hist + [second, changed], cfg)["A"]
    assert base.orders == revised.orders
    assert [row.ticker for row in base.orders] == ["AAA", "BBB"]
    assert base.orders[0].limit == pytest.approx(cfg.capital / 17 / (1 + FEE))
    assert all(row.nominal + row.commission <= cfg.capital / 17 for row in base.fills if row.side == "buy")


def test_deadline_priority_missing_deadline_and_mark_only():
    changes = {slot: bar(96, 96) for slot in (T1, T2, T3, 640, 650, 660)}
    changes[660] = bar(96, 99)
    present = run(session(DAY, changes=changes))["A"]
    assert present.fills[-1].slot == DEADLINE
    assert present.fills[-1].reason == "deadline"
    late = run(session(DAY, changes=changes | {DEADLINE: None}))["A"]
    assert late.fills[-1].slot == 880
    assert late.violations == {(DAY, "AAA")}
    open_result = run(session(DAY, changes=changes | {DEADLINE: None, 880: None, END: None}))["A"]
    buy = open_result.fills[0]
    assert len(open_result.fills) == 1
    assert open_result.remaining["AAA"] == (buy.quantity, 99)
    assert open_result.daily[DAY] == pytest.approx(99 * buy.quantity - buy.nominal - buy.commission)
    assert not open_result.intraday


def test_diagnostic_explicit_fractional_and_passive_boundary():
    hist = [replace(s, corporate_safe=None, lot=None) for s in history()]
    event = session(DAY, corporate_safe=None, lot=None)
    with pytest.raises(ValueError, match="explicit"):
        diagnose_gaps(hist + [event])
    result = diagnose_gaps(hist + [event], allow_fractional_unfiltered=True,
                           cfg=Settings(trade_from=DAY))["A"]
    assert result.diagnostic and result.fills[0].nominal == pytest.approx(10_000_000 / 17)
    assert not result.fills[0].quantity.is_integer()
    assert passive_diagnostic(bar(low=96, high=96), 96, side="buy") is None
    assert passive_diagnostic(bar(low=96, high=96), 96, side="sell") is None
    strict = bar(low=95, high=100)
    assert passive_diagnostic(strict, 96, side="buy") == (96, 1)
    assert passive_diagnostic(strict, 96, side="sell", fraction=.5) == (96, .5)
    assert passive_diagnostic(strict, 96, side="buy", fraction=0) is None


def test_known_zero_turnover_not_replaced_by_older_observations():
    hist = history()
    for i in range(DAY - 20, DAY):
        zero = replace(hist[i].bars[T1], turnover=0)
        hist[i] = replace(hist[i], bars=hist[i].bars | {T1: zero})
    result = run(session(DAY), hist=hist)["A"]
    assert result.reasons[DAY, "AAA"] == "no_reserve"


def test_carry_blocks_only_an_entry_while_previous_position_is_open():
    early = {slot: bar(96, 96) for slot in (T1, T2, T3, 640, 650, 660)}
    first = session(DAY, changes=early | {DEADLINE: None, 880: None,
                                         END: bar(96, 100, open_available=False)})
    second = session(DAY + 1, changes={T0: bar(96, 96, open_available=False),
                                       T1: bar(96, 96, open_available=False)})
    cfg = Settings(trade_from=DAY)
    blocked = simulate(history() + [first, second], cfg)["A"]
    assert blocked.reasons[DAY + 1, "AAA"] == "carry_blocks_entry"
    assert blocked.fills[-1].day == DAY + 1
    assert blocked.fills[-1].slot == T2
    assert not blocked.intraday

    first_open = replace(second, bars=second.bars | {T0: bar(96, 96), T1: bar(96, 96)})
    freed = simulate(history() + [first, first_open], cfg)["A"]
    assert freed.reasons[DAY + 1, "AAA"] == "filled"
    assert [(f.slot, f.side) for f in freed.fills if f.day == DAY + 1][:2] == [(T0, "sell"), (T1, "buy")]


def test_pressure_exit_irrevocable_after_later_recovery():
    cfg = Settings(delay=True, trade_from=DAY)
    event = session(DAY, changes={T2: bar(96, 96), T3: bar(96, 96),
                                  640: bar(96, 95), 650: bar(98, 100),
                                  660: bar(100, 100)})
    result = run(event, cfg=cfg)["C"]
    assert slots(result) == [(T2, "buy", "modeled_open"), (660, "sell", "pressure")]
