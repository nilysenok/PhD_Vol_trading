"""st31: опора строки не зависит от данных после границы. Цели, закрытые не раньше 01.01.y, не меняют строки года y и раньше (графики k и g); порча ВСЕХ данных с даты cut не меняет строки до cut; синтетика (все 12 опор и st)
и боевая панель (`lp62g`, `st`). Мутанты: (1) пол по всем данным, (2) границы v0 по всем данным (известный ответ: строка с v0 вне границ обучающих пар прогнозируется при v0 на границе), (3) график g берёт пары с целью в году y (ловит сторож PitError и, без сторожа, тест) — тесты обязаны их ловить;
немутированный код проходит те же детекторы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_k14 as K, st25_ryad as R25, st25_synt as S, st31_engine as E, st31_reg as G, st31_st as ST

PS = S.synthetic_panel(spike=("AAA", "2019-06-12", "jump", 1e6))
COLS = ("f", "opora", "repl", "pravilo", "n_par", "yakor")
CASES = [("2018-01-01", "2018-12-31"), ("2021-01-01", "2021-12-31")]
ALL = E.NAMES + ("st",)


def build(p: pd.DataFrame, name: str, h: int, check=None) -> pd.DataFrame:
    return ST.forecast(p, h)[0] if name == "st" else E.forecast(p, name, h, check=check)[0]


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
    """Цели с датой цели не раньше 01.01.y не меняют строки до конца года y включительно."""
    base = build(p, name, h, check)
    return all(same_until(base, build(targets_only(p, cut, k), name, h, check), last) for cut, last in (cases or CASES) for k in ks)


def invariant_all(p, name, h, cuts, factors=(7.0, 0.05), check=None) -> bool:
    """Порча всех данных с даты cut не меняет строки строго до cut."""
    base = build(p, name, h, check)
    return all(same_until(base, build(S.perturb(p, cut, f), name, h, check), str((pd.Timestamp(cut) - pd.Timedelta(days=1)).date())) for cut in cuts for f in factors)


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("h", [1, 5, 22])
def test_future_targets_do_not_change_rows_up_to_boundary_synthetic(name, h):
    assert invariant_targets(PS, name, h)


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("h", [1, 22])
def test_future_all_data_does_not_change_earlier_rows_synthetic(name, h):
    assert invariant_all(PS, name, h, ["2018-01-01", "2021-01-01"])


def test_future_real_panel():
    p = R25.load_panel()
    for name in ("lp62g", "st"):
        for h in (5, 22):
            assert invariant_targets(p, name, h, [("2019-01-01", "2019-12-31")], ks=(50.0,)), (name, h)
            assert invariant_all(p, name, h, ["2019-01-01"], factors=(7.0,)), (name, h)


def test_non_vacuous_replacements_and_later_rows_do_change():
    for name in ("lp62g", "lsek"):
        fr = build(PS, name, 5)
        assert fr.loc[fr["date"] < pd.Timestamp("2021-01-01"), "repl"].sum() > 0  # замены границ есть до 2021 года (иначе мутанты границ не видны)
        after = build(targets_only(PS, "2019-01-01"), name, 5)
        late = (fr["date"] >= pd.Timestamp("2019-03-01")).to_numpy() & fr["f"].notna().to_numpy()
        assert not np.array_equal(fr["f"].to_numpy()[late], after["f"].to_numpy()[late])  # строки после границы — меняются


def all_rows_floor(d0, tr, ix):
    x = d0[ix]
    return float(np.percentile(x[np.isfinite(x)], 1.0))


def all_rows_v0(v0, tr, ix):
    return float(v0[ix].min()), float(v0[ix].max())


def test_mutant_floor_from_all_data_is_caught(monkeypatch):
    for name in ("lp62g", "lpek"):
        assert invariant_all(PS, name, 5, ["2018-01-01"], factors=(0.05,))
    monkeypatch.setattr(G, "floor_value", all_rows_floor)
    assert not invariant_all(PS, "lp62g", 5, ["2018-01-01"], factors=(0.05,))  # пол по всем данным — будущее меняет прошлые строки


def check_v0_clipped_to_training_range(name: str) -> int:
    """Известный ответ: у строки с v0 вне [min, max] обучающих пар её якоря опора равна прогнозу при v0 на границе (границы «по всем данным» не задели бы ни одной строки). Возвращает число проверенных строк."""
    fr, info = E.forecast(PS, name, 5)
    pr, n = G.prep(PS), 0
    for i in np.flatnonzero((fr["date"].dt.year >= 2017).to_numpy() & ~fr["repl"].to_numpy() & fr["f"].notna().to_numpy()):
        v = info[(int(fr["yakor"].iat[i]), fr["ticker"].iat[i])]
        lo, hi = v["v0b"]
        if lo <= pr.v0[i] <= hi:
            continue
        X, _ = G.design_rows(pr, name[1], v["floor"], np.array([i]))
        X[0, -1] = min(max(pr.v0[i], lo), hi)
        np.testing.assert_allclose(fr["opora"].iat[i], (X @ np.array(v["coef"]))[0], rtol=1e-9)
        n += 1
    assert n >= 5, n  # ограничение реально задевает строки (иначе тест пуст)
    return n


@pytest.mark.parametrize("name", ["ls62g", "lp62g"])
def test_mutant_v0_bounds_from_all_data_is_caught(monkeypatch, name):
    check_v0_clipped_to_training_range(name)
    monkeypatch.setattr(G, "v0_bounds", all_rows_v0)
    with pytest.raises(AssertionError):
        check_v0_clipped_to_training_range(name)


def train_with_target_in_year(date, tp, base, d, graph, win):
    """Мутант: пары с целью в году якоря (цель закрыта до 01.01.(y+1) вместо 01.01.y)."""
    return base & (date < np.datetime64(d)) & (tp < np.datetime64(d + pd.DateOffset(years=1)))


def test_mutant_g_takes_pairs_with_target_in_year_y_is_caught_by_guard_and_without_it(monkeypatch):
    monkeypatch.setattr(G, "train_mask", train_with_target_in_year)
    with pytest.raises(K.PitError):  # сторож границ
        build(PS, "lp62g", 5)
    off = lambda *a, **k: None  # noqa: E731
    assert not invariant_targets(PS, "lp62g", 5, check=off)  # и без сторожа тест «цели будущего не меняют» падает


def test_unmutated_code_passes_the_same_detectors():
    for name in ("ls62g", "lp62g", "lpek"):
        assert invariant_targets(PS, name, 5) and invariant_all(PS, name, 5, ["2018-01-01"], factors=(0.05,))
    check_v0_clipped_to_training_range("ls62g")
