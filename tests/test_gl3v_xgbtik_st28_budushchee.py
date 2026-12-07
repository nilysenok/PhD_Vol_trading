"""st28: опора строки не зависит от данных после даты прогноза. g: цели, закрытые не раньше 01.01.y, не меняют строки года y и раньше; m: цели, закрытые не раньше 1-го числа месяца M,
не меняют строки месяца M и раньше; порча ВСЕХ данных с даты cut не меняет строки до cut. Синтетика и боевая панель. Мутанты: (1) граница месяца сдвинута на месяц вперёд,
(2) отбор пар по дате пары, а не по дате цели, (3) границы фильтра по всем данным — тесты обязаны их ловить."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_k14 as K, st25_ryad as R25, st25_synt as S, st28_engine as E

PS = S.synthetic_panel(spike=("AAA", "2019-06-12", "jump", 1e6))
COLS = ("f", "opora", "repl", "pravilo", "n_par", "yakor")
CASES = {"g": [("2018-01-01", "2018-12-31"), ("2021-01-01", "2021-12-31")], "m": [("2018-05-01", "2018-05-31"), ("2019-07-01", "2019-07-31"), ("2021-01-01", "2021-01-31")]}


def same_until(a: pd.DataFrame, b: pd.DataFrame, last: str) -> bool:
    """Строки с датой не позже `last` равны побитно."""
    m = (a["date"] <= pd.Timestamp(last)).to_numpy()
    for c in COLS:
        x, y = a[c].to_numpy()[m], b[c].to_numpy()[m]
        if not (np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else np.array_equal(x, y)):
            return False
    return True


def targets_only(p: pd.DataFrame, cut: str, k: float = 50.0) -> pd.DataFrame:
    q, c = p.copy(), pd.Timestamp(cut)
    for h in S.HORIZONS:
        q[f"y{h}"] = np.where((q[f"tp{h}"] >= c).to_numpy(), q[f"y{h}"] * k, q[f"y{h}"])
    return q


def invariant_targets(p, variant, h, cases=None, ks=(50.0, 0.02)) -> bool:
    """Цели с датой цели не раньше границы (cut) не меняют строки до конца периода границы (год g / месяц m включительно)."""
    base = E.build(p, variant, h)[0]
    return all(same_until(base, E.build(targets_only(p, cut, k), variant, h)[0], last) for cut, last in (cases or CASES[variant]) for k in ks)


def invariant_all(p, variant, h, cuts, factors=(7.0, 0.05)) -> bool:
    """Порча всех данных с даты cut (границы периода) не меняет строки строго до cut."""
    base = E.build(p, variant, h)[0]
    return all(same_until(base, E.build(S.perturb(p, cut, f), variant, h)[0], str((pd.Timestamp(cut) - pd.Timedelta(days=1)).date())) for cut in cuts for f in factors)


@pytest.mark.parametrize("variant", ["g", "m"])
@pytest.mark.parametrize("h", [1, 5, 22])
def test_future_targets_do_not_change_rows_up_to_boundary_synthetic(variant, h):
    assert invariant_targets(PS, variant, h)


@pytest.mark.parametrize("variant,cuts", [("g", ["2018-01-01", "2021-01-01"]), ("m", ["2018-05-01", "2019-07-01", "2021-01-01"])])
@pytest.mark.parametrize("h", [1, 22])
def test_future_all_data_does_not_change_earlier_rows_synthetic(variant, cuts, h):
    assert invariant_all(PS, variant, h, cuts)


def test_future_real_panel():
    p = R25.load_panel()
    for variant, cases, cuts in (("g", [("2019-01-01", "2019-12-31")], ["2019-01-01"]), ("m", [("2019-06-01", "2019-06-30"), ("2020-01-01", "2020-01-31")], ["2019-06-01"])):
        for h in (5, 22):
            assert invariant_targets(p, variant, h, cases, ks=(50.0,)), (variant, h)
            assert invariant_all(p, variant, h, cuts, factors=(7.0,)), (variant, h)


def test_non_vacuous_replacements_and_later_rows_do_change():
    for v in ("g", "m"):
        fr, _ = E.build(PS, v, 5)
        assert fr.loc[fr["date"] < pd.Timestamp("2021-01-01"), "repl"].sum() > 0  # замены фильтра есть до 2021 года (иначе мутант (3) не виден)
        after = E.build(targets_only(PS, "2019-01-01"), v, 5)[0]
        late = (fr["date"] >= pd.Timestamp("2019-03-01")).to_numpy() & fr["f"].notna().to_numpy()
        assert not np.array_equal(fr["f"].to_numpy()[late], after["f"].to_numpy()[late])  # строки после границы — меняются


def next_month(dates):
    return (pd.to_datetime(dates).to_period("M") + 1).to_timestamp().to_numpy("datetime64[ns]")


def by_pair_date(date, tp, base, d):
    return base & (date < np.datetime64(d)) & (date >= np.datetime64(d - pd.DateOffset(months=K.WIN_MONTHS)))


def all_data_stats(yt, tr, ticker_rows):
    y = yt[ticker_rows]
    y = y[np.isfinite(y)]
    return float(y.min()), float(y.max()), float(y.mean())


def test_mutant_month_boundary_shifted_forward_is_caught(monkeypatch):
    monkeypatch.setattr(E, "anchor_m", next_month)
    assert not invariant_targets(PS, "m", 5)  # цели того же месяца попали в обучение


def test_mutant_selection_by_pair_date_is_caught_by_guard_and_without_it(monkeypatch):
    monkeypatch.setattr(E, "window_mask", by_pair_date)
    for v in ("g", "m"):
        with pytest.raises(K.PitError):  # сторож границ
            E.build(PS, v, 5)
    monkeypatch.setattr(E, "pit_check_win", lambda *a, **k: None)
    for v in ("g", "m"):
        assert not invariant_targets(PS, v, 5)  # и без сторожа тест «цели будущего не меняют» падает


def test_mutant_filter_bounds_from_all_data_is_caught(monkeypatch):
    monkeypatch.setattr(K, "filter_stats", all_data_stats)
    for v in ("g", "m"):
        assert not invariant_targets(PS, v, 5)


def test_unmutated_code_passes_the_same_detectors():
    for v in ("g", "m"):
        assert invariant_targets(PS, v, 5) and invariant_all(PS, v, 5, [CASES[v][0][0]])
