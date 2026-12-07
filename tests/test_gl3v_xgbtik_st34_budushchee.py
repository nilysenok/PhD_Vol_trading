"""st34: опора строки не зависит от данных после границы. Цели с датой цели не раньше границы (01.01.y; 1-е число месяца — у графика m) не меняют строки до конца периода границы; порча ВСЕХ данных с даты cut не меняет
строки до cut; синтетика — все семь опор, боевая панель — `lpc62m`, `lxc62m`. Мутанты (каждый пойман): (1) обучающий максимум скачка по всем данным — в `test_gl3v_xgbtik_st34_znanie.py` (известный ответ: максимум
по всем данным не ограничивает ни одной строки, и прошлые строки от будущего не зависят, поэтому детектор «будущее» его не видит); (3) общая регрессия берёт пары
с целью после границы; (4) константа общая для всех бумаг; (5) граница месяца сдвинута вперёд (сторож PitError и, без сторожа, тест). Немутированный код проходит те же детекторы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_k14 as K, st25_ryad as R25, st25_synt as S, st34_engine as E, st34_reg as R

PS = S.synthetic_panel(spike=("AAA", "2019-06-12", "jump", 1e6))
COLS = ("f", "opora", "repl", "pravilo", "n_par", "yakor")
CASES_Y = [("2018-01-01", "2018-12-31"), ("2021-01-01", "2021-12-31")]  # графики k и g: цели от 01.01.y не меняют строки года y
CASES_M = [("2018-01-01", "2018-01-31"), ("2019-06-01", "2019-06-30"), ("2021-07-01", "2021-07-31")]  # график m: цели от 1-го числа месяца не меняют строки этого месяца
OFF = lambda *a, **k: None  # noqa: E731


def build(p: pd.DataFrame, name: str, h: int, check=None) -> pd.DataFrame:
    return E.forecast(p, name, h, check=check)[0]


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


def invariant_targets(p, name, h, cases=None, ks=(50.0, 0.02), check=None) -> bool:
    """Цели с датой цели не раньше границы не меняют строки до конца периода границы."""
    base = build(p, name, h, check)
    cases = cases or (CASES_M if name[-1] == "m" else CASES_Y + CASES_M)
    return all(same_until(base, build(targets_only(p, cut, k), name, h, check), last) for cut, last in cases for k in ks)


def invariant_all(p, name, h, cuts, factors=(7.0, 0.05), check=None) -> bool:
    """Порча всех данных с даты cut не меняет строки строго до cut."""
    base = build(p, name, h, check)
    return all(same_until(base, build(S.perturb(p, cut, f), name, h, check), str((pd.Timestamp(cut) - pd.Timedelta(days=1)).date())) for cut in cuts for f in factors)


@pytest.mark.parametrize("name", E.NAMES)
@pytest.mark.parametrize("h", [1, 5, 22])
def test_future_targets_do_not_change_rows_up_to_boundary_synthetic(name, h):
    assert invariant_targets(PS, name, h)


@pytest.mark.parametrize("name", E.NAMES)
@pytest.mark.parametrize("h", [1, 22])
def test_future_all_data_does_not_change_earlier_rows_synthetic(name, h):
    assert invariant_all(PS, name, h, ["2018-01-01", "2019-06-01"])


def test_future_real_panel():
    p = R25.load_panel()
    for name in ("lpc62m", "lxc62m"):
        for h in (5, 22):
            assert invariant_targets(p, name, h, [("2019-06-01", "2019-06-30"), ("2019-01-01", "2019-01-31")], ks=(50.0,)), (name, h)
            assert invariant_all(p, name, h, ["2019-06-01"], factors=(7.0,)), (name, h)


def test_non_vacuous_later_rows_do_change():
    for name in ("lpc62m", "lxc62m"):
        fr = build(PS, name, 5)
        after = build(targets_only(PS, "2019-06-01"), name, 5)
        late = (fr["date"] >= pd.Timestamp("2019-08-01")).to_numpy() & fr["f"].notna().to_numpy()
        assert not np.array_equal(fr["f"].to_numpy()[late], after["f"].to_numpy()[late])  # строки после границы — меняются


def train_with_target_after_boundary(date, tp, base, d, graph, win):
    """Мутант: пары с целью после границы (цель закрыта до D + 1 год вместо D)."""
    return base & (date < np.datetime64(d)) & (tp < np.datetime64(d + pd.DateOffset(years=1)))


def test_mutant_common_regression_takes_pairs_with_target_after_boundary_is_caught(monkeypatch):
    from models_v2.gl3v.xgbtik import st31_reg as G
    assert invariant_targets(PS, "lxc62g", 5)
    monkeypatch.setattr(G, "train_mask", train_with_target_after_boundary)
    with pytest.raises(K.PitError):  # сторож границ
        build(PS, "lxc62g", 5)
    assert not invariant_targets(PS, "lxc62g", 5, check=OFF)  # и без сторожа тест «цели будущего не меняют» падает


def one_constant_block(sizes):
    """Мутант: «константа» — единицы во всех столбцах (общая для всех бумаг): матрица вырождена."""
    return np.ones((sum(sizes), len(sizes)))


def test_mutant_one_constant_for_all_tickers_is_caught(monkeypatch):
    base = build(PS, "lxc62g", 5)
    assert base["f"].notna().sum() > 5000
    monkeypatch.setattr(R, "const_block", one_constant_block)
    bad = build(PS, "lxc62g", 5)
    assert bad["f"].notna().sum() == 0  # общая константа: ранг меньше числа столбцов — опоры нет (известный ответ «константы свои» не выполнен)


def anchor_next_month(y, mo):
    d = pd.Timestamp(y, 1 if mo is None else mo, 1)
    return d if mo is None else d + pd.DateOffset(months=1)


def test_mutant_month_boundary_shifted_forward_is_caught_by_guard_and_without_it(monkeypatch):
    assert invariant_targets(PS, "lpc62m", 5)
    monkeypatch.setattr(R, "anchor_date", anchor_next_month)
    with pytest.raises(K.PitError):  # сторож границ (считает границу заново из года и месяца)
        build(PS, "lpc62m", 5)
    assert not invariant_targets(PS, "lpc62m", 5, cases=[("2019-06-01", "2019-06-30")], check=OFF)  # и без сторожа тест падает


def test_unmutated_code_passes_the_same_detectors():
    for name in ("lpc62m", "lxc62m", "lxc62g"):
        assert invariant_targets(PS, name, 5) and invariant_all(PS, name, 5, ["2018-01-01"], factors=(0.05,))
