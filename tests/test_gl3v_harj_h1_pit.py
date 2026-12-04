"""HARJ-H1: PIT «закрыто + 1» (Т1, Т5): обучение якоря и σ̂² — только пары с датой ≤ 31.12.(a − 2); КЛ1 — только пары с t⁺ ≤ d. Мутанты — источник-копии с одной подложенной правкой."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_h1 import calc, kit, spec as S
from models_v2.gl3v.kal import pit

CALC = "models_v2.gl3v.harj_h1.calc"
A = 2021  # якорь проверки: обучение — пары до 31.12.2019; год a − 1 = 2020 и далее — «будущее» для модели якоря


def _raws():
    raw = kit.raw_panel(seed=7)
    return kit.finish(raw), kit.finish(kit.perturb(raw, "2020-02-01", 3.0))


def prop_anchor_pit(mod, step_n: str):
    """Коэффициенты, σ̂², число пар и границы фильтра якоря не меняются, если испортить данные с 01.02.(a − 1) (с запасом на цель последней обучающей пары в январе a − 1)."""
    p0, p1 = _raws()
    s = S.BY_N[step_n]
    m0, m1 = kit.anchor_model(mod, p0, s, A), kit.anchor_model(mod, p1, s, A)
    assert m0["n_train"] == m1["n_train"]
    assert np.array_equal(m0["coef"], m1["coef"]), "обучение якоря увидело данные после 31.12.(a − 2)"
    assert m0["s2"] == m1["s2"], "σ̂² увидела данные после 31.12.(a − 2)"
    assert (m0["lo"], m0["hi"], m0["mean"]) == (m1["lo"], m1["hi"], m1["mean"])


@pytest.mark.parametrize("n", ["1a", "1b", "1v", "3"])
def test_anchor_does_not_see_future(n):
    prop_anchor_pit(calc, n)


@pytest.mark.parametrize("tag,old,new", [
    ("train_to_a_minus_1", "return engine._train_idx(cfg, st, pr, None, a)[0]", 'return pr.index[pr["date"].dt.year < a].to_numpy()'),
    ("train_to_a", "return engine._train_idx(cfg, st, pr, None, a)[0]", 'return pr.index[pr["date"].dt.year <= a].to_numpy()'),
])
def test_train_mutants_caught(tag, old, new):
    mod = kit.load_mutant(CALC, old, new, tag)
    with pytest.raises((AssertionError, calc.PitError, mod.PitError)):
        prop_anchor_pit(mod, "1v")


def test_sigma_mutant_with_forecast_year_caught():
    mod = kit.load_mutant(CALC, "    return tr\n", '    return pr.index[pr["date"].dt.year <= a].to_numpy()\n', "s2_with_year_a")
    with pytest.raises(AssertionError):
        prop_anchor_pit(mod, "1v")


def test_pit_guard_refuses_unclosed_target():
    """Защита: цель обучающей пары не раньше 1 января года якоря → PitError (пара с датой 30.12.(a − 1) и целью в январе a)."""
    p0, _ = _raws()
    mod = kit.load_mutant(CALC, "return engine._train_idx(cfg, st, pr, None, a)[0]", 'return pr.index[pr["date"].dt.year < a].to_numpy()', "guard")
    with pytest.raises(mod.PitError):
        kit.anchor_model(mod, p0, S.BY_N["1v"], A)


def test_anchor_schedule_k2_and_k1():
    from models_v2.gl3v.t1s5 import calc as C5

    assert [C5.anchor(y, 2) for y in range(2017, 2026)] == [2017, 2017, 2019, 2019, 2021, 2021, 2023, 2023, 2025]
    assert [C5.anchor(y, 1) for y in range(2017, 2026)] == list(range(2017, 2026))


def _kl_frame():
    rng = np.random.default_rng(11)
    days = pd.bdate_range("2018-01-01", periods=400)
    rows = []
    for t in ("A", "B", "C"):
        rv = 1e-4 * np.exp(rng.normal(0, 0.5, len(days)))
        f = 1e-4 * np.exp(rng.normal(0, 0.3, len(days)))
        rows.append(pd.DataFrame({"date": days, "ticker": t, "rv": rv, "f": f, "tp": list(days[1:]) + [days[-1] + pd.offsets.BDay(1)]}))
    return pd.concat(rows, ignore_index=True)


def prop_kl1_pit(factor_fn):
    """c_d по датам ≤ d₀ не меняется, если испортить rv пар с t⁺ > d₀ (в том числе с t⁺ = d₀ + 1 день)."""
    fr = _kl_frame()
    d0 = pd.Timestamp("2019-03-28")  # четверг: следующий торговый день — пятница, ровно d₀ + 1 календарный день
    c0 = factor_fn(fr, "KL1")
    bad = fr.copy()
    m = bad["tp"] > d0
    bad.loc[m, "rv"] = bad.loc[m, "rv"] * 5.0
    c1 = factor_fn(bad, "KL1")
    up = (fr["date"] <= d0).to_numpy()
    assert (c0 != 1.0).any()  # проверка не вырождена: закрытых пар больше 60
    assert np.array_equal(c0[up], c1[up]), "КЛ1 увидела пары с t⁺ > d"


def test_kl1_uses_only_closed_pairs():
    prop_kl1_pit(pit.factor)


def test_kl1_mutant_tplus_le_d_plus_1_caught():
    src_old = "n = np.searchsorted(tp[o], d_query, side=\"right\")"
    mod = kit.load_mutant("models_v2.gl3v.kal.pit", src_old, "n = np.searchsorted(tp[o], d_query + np.timedelta64(1, 'D'), side=\"right\")", "kl1_d_plus_1")
    with pytest.raises(AssertionError):
        prop_kl1_pit(mod.factor)


def test_apply_kl1_wiring_is_project_factor():
    """Слой ступени 4/5 — путь проекта: F·c, c = `kal.pit.factor` по закрытым парам; меньше 60 пар — c = 1."""
    fr = _kl_frame()
    out = calc.apply_kl1(fr)
    assert np.array_equal(out["c"].to_numpy(), pit.factor(fr[["date", "ticker", "rv", "f", "tp"]], "KL1"))
    assert np.allclose(out["f"].to_numpy(), fr["f"].to_numpy() * out["c"].to_numpy(), rtol=0, atol=0) and (out["c"].iloc[:3] == 1.0).all()


def test_kl1_wiring_mutant_tplus_caught_through_apply_kl1(monkeypatch):
    mod = kit.load_mutant("models_v2.gl3v.kal.pit", "n = np.searchsorted(tp[o], d_query, side=\"right\")", "n = np.searchsorted(tp[o], d_query + np.timedelta64(1, 'D'), side=\"right\")", "kl1_wire")
    monkeypatch.setattr(pit, "factor", mod.factor)
    with pytest.raises(AssertionError):
        prop_kl1_pit(lambda df, v: calc.apply_kl1(df)["c"].to_numpy())
