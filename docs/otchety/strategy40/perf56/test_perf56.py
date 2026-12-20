"""Small deterministic tests. The full matrix benchmark exercises both roles separately."""
from datetime import date
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

from benchmark import ROOT, exact
from parallel56 import dispatch


@pytest.fixture
def six(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "S6"))
    monkeypatch.syspath_prepend(str(ROOT / "S6" / "conflict"))
    import fast6
    return fast6


@pytest.mark.parametrize("role", ["author", "independent"])
def test_s5_shadow_and_empty_dates(role, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "S5"))
    import fast5
    from candidate.projection import Panel, FIELDS
    from s505.artificial import window

    day = date(2018, 1, 16)
    rows = list(window(day, "IRAO", 5, 10))
    raw = {k: np.array([float(getattr(b, k)) * 100 for b in rows]) for k in FIELDS}
    raw.update(vremya=[b.time for b in rows], volume=np.full(len(rows), .01))
    norm = {k: raw[k] / 100 for k in FIELDS}
    # One ULP in the shadow tape must not alter the exact decision tape.
    norm["close"][4] = np.nextafter(norm["close"][4], np.inf)
    panel = Panel({day: {"IRAO": (0, len(rows))}}, {"IRAO": raw}, {"IRAO": [False]*len(rows)},
                  {"IRAO": norm}, {}, role)
    signals, plans, context, units = fast5.ref.collect(panel)
    with dispatch(1, fast5.Worker, SimpleNamespace(panel=panel)) as run:
        active, *actual = fast5.collect(run, 1)
    assert active == {(day, "IRAO"): signals[day, "IRAO"]}
    assert len(context) == 31042 and units.unit_ulp.sum() == 1
    exact([plans, context, units], actual, "S5")


def synthetic_clock(minutes, banned=False):
    friday = pd.Timestamp("2018-02-16")
    times = pd.DatetimeIndex([friday + pd.Timedelta(minutes=m) for m in minutes])
    bars = pd.DataFrame(dict(vremya=times, open=np.arange(len(times)) + 100.,
                             zapret_div=(times == friday + pd.Timedelta(minutes=1100)) & banned))
    dates = [d for d in times.normalize().unique() if d + pd.Timedelta(minutes=1060) in times]
    events = pd.DataFrame([dict(ticker="AFLT", strategy="S6", signal_date=d,
                                signal_time=d + pd.Timedelta(minutes=1070), source_id=str(d),
                                bar=times.get_loc(d + pd.Timedelta(minutes=1060))) for d in dates])
    return bars, events


MONDAY = 3 * 1440


@pytest.mark.parametrize("tail", [
    [], [1090], [1130], [1140], [1100, 1110, 1130],
    [1110, MONDAY+600, MONDAY+610, MONDAY+1060, MONDAY+1100],
    [1100, 1110, MONDAY+1060, MONDAY+1070, MONDAY+1100],
    [1100, MONDAY+1060, MONDAY+1100], [1100, MONDAY+1440+600],
    [1140, MONDAY+1060, MONDAY+1100, MONDAY+1440+630],
])
@pytest.mark.parametrize("banned", [True, False])
def test_s6_sparse_clock(six, tail, banned):
    bars, events = synthetic_clock([600, 610, 1060, *tail], banned)
    clock = six.SparseClock(bars)
    for selected in (events, events.iloc[:0], events.iloc[1:]):
        expected = six.simulate(bars, selected, "AFLT", bars.vremya.iloc[-1] + six.ref.STEP)
        exact(expected, clock.execute(selected, "AFLT"), "S6")


def test_s6_wrong_clock(six):
    bars, events = synthetic_clock([1060, 1100, 1110])
    clock = six.SparseClock(bars)
    with pytest.raises(ValueError):
        clock.execute(events.assign(strategy="S5"), "AFLT")
    with pytest.raises(ValueError):
        clock.execute(pd.concat([events, events]), "AFLT")
    with pytest.raises(ValueError):
        six.SparseClock(bars.iloc[::-1])


@pytest.mark.parametrize("value", [-0., np.nextafter(0., 1.)])
def test_strict_bits(value):
    with pytest.raises(AssertionError):
        exact(pd.DataFrame({"n": [0.]}), pd.DataFrame({"n": [value]}), "money")


def test_process_order_and_exceptions():
    with dispatch(2, str, "xy") as run:
        assert list(run("index", ["y", "x", "y"])) == [1, 0, 1]
        with pytest.raises(ValueError):
            list(run("index", ["absent"]))
