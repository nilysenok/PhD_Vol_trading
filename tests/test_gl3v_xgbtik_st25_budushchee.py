"""st25: опора строки года y не зависит от данных с датой цели не раньше 01.01.y (кроме собственных регрессоров строки — они не позже t). Синтетика, боевая панель и мутанты:
(б) регрессия года y оценена на парах самого года y, (в) лаг скачка сдвинут в будущее, (г) границы фильтра по всем данным — тест обязан их ловить."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_k14 as K, st25_ryad as R, st25_synt as S

PS = S.synthetic_panel(spike=("AAA", "2019-06-12", "jump", 1e6))
FACTORS = (7.0, 0.05)  # будущее вверх и вниз
COLS = ("f", "opora", "repl", "pravilo", "n_par", "yakor")


def same_before(a: pd.DataFrame, b: pd.DataFrame, cut: str) -> bool:
    """Строки с датой раньше cut равны побитно (f, opora — с пропусками на тех же местах)."""
    m = (a["date"] < pd.Timestamp(cut)).to_numpy()
    for c in COLS:
        x, y = a[c].to_numpy()[m], b[c].to_numpy()[m]
        if not (np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else np.array_equal(x, y)):
            return False
    return True


def invariant(p, cut, variant="p1", h=5, factors=FACTORS) -> bool:
    base, _ = R.build(p, variant, h)
    return all(same_before(base, R.build(S.perturb(p, cut, f), variant, h)[0], cut) for f in factors)


@pytest.mark.parametrize("variant,h", [("p1", 1), ("p1", 5), ("p1", 22), ("p2", 5), ("p2", 22)])
@pytest.mark.parametrize("cut", ["2018-01-01", "2021-01-01"])
def test_future_does_not_change_earlier_rows_synthetic(variant, h, cut):
    assert invariant(PS, cut, variant, h)


def test_non_vacuous_replacements_and_changes_exist():
    fr, _ = R.build(PS, "p1", 5)
    assert fr.loc[fr["date"] < pd.Timestamp("2021-01-01"), "repl"].sum() > 0  # замены фильтра есть до 2021 года (иначе мутант (г) не виден)
    after = R.build(S.perturb(PS, "2021-01-01", 7.0), "p1", 5)[0]
    assert not np.array_equal(fr["f"].to_numpy()[fr["date"] >= pd.Timestamp("2022-01-01")], after["f"].to_numpy()[fr["date"] >= pd.Timestamp("2022-01-01")], equal_nan=True)  # а строки после — меняются


def test_only_targets_changed_keeps_earlier_rows():
    q = PS.copy()
    cut = pd.Timestamp("2021-01-01")
    for h in S.HORIZONS:
        q[f"y{h}"] = np.where((q[f"tp{h}"] >= cut).to_numpy(), q[f"y{h}"] * 50.0, q[f"y{h}"])
    for v in ("p1", "p2"):
        assert same_before(R.build(PS, v, 22)[0], R.build(q, v, 22)[0], "2021-01-01")


def own_year(date, tp, base, d):
    return base & (date >= np.datetime64(d)) & (date < np.datetime64(d + pd.DateOffset(years=1)))


def test_mutant_b_regression_on_own_year_is_caught(monkeypatch):
    monkeypatch.setattr(K, "train_mask", own_year)
    monkeypatch.setattr(K, "early_mask", own_year)
    with pytest.raises(K.PitError):  # сторож границ обучения
        R.build(PS, "p1", 5)
    monkeypatch.setattr(K, "pit_check", lambda *a, **k: None)  # без сторожа ловит сам тест «будущее не влияет»
    assert not invariant(PS, "2021-01-01", "p1", 5)


def test_mutant_c_jump_lag_into_future_is_caught(monkeypatch):
    monkeypatch.setattr(K, "jump_lag", lambda p, k: p.groupby("ticker", sort=False)["jump"].shift(-k).to_numpy(dtype=float))
    assert not invariant(PS, "2021-01-01", "p1", 5)


def test_mutant_d_filter_bounds_from_all_data_is_caught(monkeypatch):
    def all_rows(yt, tr, ix):
        y = yt[ix]
        return float(y.min()), float(y.max()), float(y.mean())
    monkeypatch.setattr(K, "filter_stats", all_rows)
    assert not invariant(PS, "2021-01-01", "p1", 5)


def test_unmutated_code_passes_the_same_detectors():
    assert invariant(PS, "2021-01-01", "p1", 5) and invariant(PS, "2021-01-01", "p2", 5)


@pytest.fixture(scope="module")
def real_panel():
    return R.load_panel()


@pytest.mark.parametrize("variant,h", [("p1", 5), ("p2", 22)])
def test_real_panel_future_substitution_keeps_rows_bitwise(real_panel, variant, h):
    """Боевая панель: подмена всех данных с 01.01.2024 (вверх и вниз) и целей, закрытых с этой даты, не меняет ни одной строки опоры до 2024 года."""
    assert invariant(real_panel, "2024-01-01", variant, h)
