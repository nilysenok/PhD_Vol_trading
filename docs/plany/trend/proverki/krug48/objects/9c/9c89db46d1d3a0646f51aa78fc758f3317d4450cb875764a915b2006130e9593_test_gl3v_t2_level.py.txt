"""T2-T: поправка уровня X5 (S1–S4, `t2.level`): формулы на известных ответах, множитель умножается, остатки только закрытых
блоков (№ 102 «закрыто + 1»), ES-блок вне обучения (№ 99). Мутанты — копии `level` в scratchpad."""
from __future__ import annotations

import copy
import functools
import types

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t2_helpers import caught, end_of, fast_env, make_ctx, mutant, real, synth_panel

E1 = np.array([0.5, -0.5, 0.5, -0.5])
E2 = np.array([1.0, -1.0, 1.0, -1.0])


def _blocks():
    """Два блока с остатками E1, E2 (e = ln(y/f)); f = 1."""
    return [(np.ones(4), np.exp(E1)), (np.ones(4), np.exp(E2))]


def check_factor(L, mp=None) -> None:
    b = _blocks()
    allr = np.concatenate([E1, E2])
    assert np.isclose(L.factor("S1", b), np.exp(0.5)), "S1: exp(s²/2), s² — дисперсия остатков последнего блока (ddof=0 в коде)"
    assert np.isclose(L.factor("S2", b), np.exp((1.4826 * 1.0) ** 2 / 2)), "S2: (1,4826·MAD)² последнего блока"
    assert np.isclose(L.factor("S3", b), np.exp(np.var(allr) / 2)), "S3: дисперсия по всем блокам"
    assert np.isclose(L.factor("S4", b), np.mean(np.exp(allr))), "S4: среднее RV/F0 по парам всех блоков"
    with pytest.raises(ValueError):
        L.factor("S0", b)


def check_apply(L, mp) -> None:
    """F = factor·F0 (умножение), множитель шага записан в `factor`, у каждого шага свой."""
    mp.setattr(L.steps, "hp_for", lambda sp, h, Y: {})
    mp.setattr(L, "block_f0", lambda ctx, sp, Y, seed, hp: [(np.ones(4), np.exp(E2 * (Y - 2016)))])
    df = pd.DataFrame({"step": [2017, 2018, 2018, 2019, 2020, 2021], "F0": [2.0] * 6, "F": [2.0] * 6})
    out = L.apply(types.SimpleNamespace(h=5), real("spec").Spec(), 42, df, "S1")
    k = np.exp((np.array([1, 2, 2, 3, 4, 5]) ** 2.0) / 2)
    assert np.allclose(out["factor"], k) and np.allclose(out["F"], 2.0 * k), "F ≠ F0·factor шага"
    assert (df["F"] == 2.0).all(), "apply изменил входной ряд"


@functools.lru_cache(maxsize=None)
def _P():
    return synth_panel(4)


HP1 = {"max_depth": 3, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1,
       "reg_alpha": 0.0, "reg_lambda": 1.0, "gamma": 0.0}


def check_pit(L, mp, tmp) -> None:
    """Остатки поправки шага Y берутся только по закрытым парам (t⁺ ≤ 31.12.Y−1): подмена целей пар с t⁺ позже
    31.12.2018 не меняет множитель шагов ≤ 2019 и меняет шаг 2020; блок ES не пересекается с обучением."""
    fast_env(mp, tmp)
    cx = make_ctx(mp, _P(), h=5)
    sp = real("spec").Spec(level="S1")
    seen = []
    f_es = real("steps").fit_es
    mp.setattr(real("steps"), "fit_es", lambda X, y, tr, va, hp, seed, cap: (seen.append((np.array(tr), np.array(va))), f_es(X, y, tr, va, hp, seed, cap))[1])
    df = pd.DataFrame({"step": list(range(2017, 2022)), "F0": 1.0, "F": 1.0})
    a = L.apply(cx, sp, 42, df, "S1")
    assert all(not set(tr) & set(va) for tr, va in seen), "блок валидации поправки входит в обучение блока (№ 99)"
    assert all(cx.tp[tr].max() <= cx.tp[va].min() for tr, va in seen), "обучение блока заходит за начало валидации (t⁺)"
    c2 = copy.copy(cx)
    c2.y = cx.y.copy()
    c2.y[cx.tp > end_of(2018)] *= 7.0
    b = L.apply(c2, sp, 42, df, "S1")
    f1, f2 = a.groupby("step")["factor"].first(), b.groupby("step")["factor"].first()
    assert np.allclose(f1.loc[:2019], f2.loc[:2019], rtol=0, atol=0), "№ 102: множитель шага Y использует пары с t⁺ ≥ 01.01.Y («закрыто + 1»)"
    assert not np.isclose(f1.loc[2020], f2.loc[2020]), "контроль мощности: подмена целей 2019 обязана менять шаг 2020"


def test_level_honest(monkeypatch, tmp_path):
    L = real("level")
    check_factor(L)
    check_apply(L, monkeypatch)


def test_pit_honest(monkeypatch, tmp_path):
    check_pit(real("level"), monkeypatch, tmp_path)


F_MUT = [
    ("s1_exp_s2_not_half", ("np.exp(np.var(e[-1]) / 2.0)", "np.exp(np.var(e[-1]))")),
    ("s1_first_block", ("np.exp(np.var(e[-1]) / 2.0)", "np.exp(np.var(e[0]) / 2.0)")),
    ("s2_without_1_4826", ("(1.4826 * np.median", "(np.median")),
    ("s3_last_block_only", ("np.var(np.concatenate(e))", "np.var(e[-1])")),
    ("s4_median", ("np.mean(np.concatenate([y / f for f, y in blocks]))", "np.median(np.concatenate([y / f for f, y in blocks]))")),
]


@pytest.mark.parametrize("tag,repl", F_MUT, ids=[m[0] for m in F_MUT])
def test_factor_mutants_caught(tag, repl):
    assert caught(check_factor, mutant("level", repl, tag="lv_" + tag)), f"мутант {tag} не пойман"


def test_apply_mutant_divides_caught(monkeypatch):
    M = mutant("level", ('out.loc[mask, "F0"] * k', 'out.loc[mask, "F0"] / k'), tag="lv_divide")
    assert caught(check_apply, M, monkeypatch), "мутант «F = F0/k» не пойман"


P_MUT = [
    ("blocks_with_year_Y", ("for b in ctx.blocks(Y):", "for b in ctx.blocks(Y + 1):")),
    ("block_next_year", ("tr, va = ctx.block(b, valid)", "tr, va = ctx.block(b + 1, valid)")),
    ("es_block_in_training", ("tr, va = ctx.block(b, valid)", "tr, va = ctx.block(b, valid)\n        tr = np.union1d(tr, va)")),
]


@pytest.mark.parametrize("tag,repl", P_MUT, ids=[m[0] for m in P_MUT])
def test_pit_mutants_caught(tag, repl, monkeypatch, tmp_path):
    assert caught(check_pit, mutant("level", repl, tag="lv_" + tag), monkeypatch, tmp_path), f"мутант {tag} не пойман"
