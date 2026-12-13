"""T2-T: контроли K-a (среднее обучающих пар) и K-b (циклический сдвиг признаков бумаги, 30 перестановок, p) — `t2.ctrl` (М-14, М-15).
Известные ответы; мутанты — копии `ctrl` в scratchpad. K-b «в силе»: на информативном признаке сдвиг ухудшает D1."""
from __future__ import annotations

import functools
import types

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq
from tests.gl3v_t2_helpers import caught, end_of, fast_env, make_ctx, mutant, real, synth_panel

HP1 = {"max_depth": 3, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1,
       "reg_alpha": 0.0, "reg_lambda": 1.0, "gamma": 0.0}


@functools.lru_cache(maxsize=None)
def _P():
    return synth_panel(5)


def check_ka(C, mp) -> None:
    """F = среднее RV_{t+h} обучающих пар (t⁺ ≤ 31.12.Y−1) бумаги — независимый расчёт pandas по панели."""
    cx = make_ctx(mp, _P(), h=5)
    df = C.k_a(cx)
    d = pd.DataFrame({"ticker": cx.ticker, "tp": cx.tp, "y": cx.y, "year": cx.year})
    for Y in range(2017, 2022):
        mu = d[d["tp"] <= end_of(Y - 1)].groupby("ticker")["y"].mean()
        s = df[df["step"] == Y]
        assert len(s) == int((cx.year == Y).sum())
        assert np.allclose(s["F"], s["ticker"].map(mu), rtol=1e-12), f"K-a {Y}: не среднее обучающих пар t⁺ ≤ 31.12.{Y - 1}"
    assert (df["trees"] == 0).all() and np.array_equal(df["F"], df["F0"])


KA_MUT = [("mean_over_all_rows", ("tr = ctx.full(Y, valid)", "tr = np.arange(ctx.n)")),
          ("median_not_mean", (".groupby(ctx.ticker[tr]).mean()", ".groupby(ctx.ticker[tr]).median()"))]


def test_ka_honest(monkeypatch):
    check_ka(real("ctrl"), monkeypatch)


@pytest.mark.parametrize("tag,repl", KA_MUT, ids=[m[0] for m in KA_MUT])
def test_ka_mutants_caught(tag, repl, monkeypatch):
    assert caught(check_ka, mutant("ctrl", repl, tag="ka_" + tag), monkeypatch), f"мутант {tag} не пойман"


LAGS = {"AAA": 300, "BBB": 500, "CCC": 701}


def check_shift(C, mp) -> None:
    """Циклический сдвиг на lag строк бумаги по порядку дат: строки не теряются, у каждой бумаги один лаг, цели и даты прежние."""
    cx = make_ctx(mp, _P(), h=5)
    X0 = cx.X.copy()
    c = C.shifted(cx, {"AAA": 300, "BBB": 500})
    assert np.array_equal(cx.X, X0, equal_nan=True), "shifted изменил исходный контекст"
    assert c.y is cx.y and c.date is cx.date and c.tp is cx.tp, "цели и даты обязаны остаться прежними"
    for tk, lag in (("AAA", 300), ("BBB", 500), ("CCC", 0)):
        idx = np.flatnonzero(cx.ticker == tk)
        idx = idx[np.argsort(cx.date[idx], kind="stable")]
        assert np.array_equal(c.X[idx], np.roll(X0[idx], lag, axis=0), equal_nan=True), f"{tk}: сдвиг не циклический на {lag} строк"
        assert np.array_equal(np.sort(c.X[idx], axis=0), np.sort(X0[idx], axis=0), equal_nan=True), f"{tk}: потеря строк"
    assert not np.array_equal(c.X, X0, equal_nan=True)


SH_MUT = [("lag_ignored", ("X[idx] = ctx.X[np.roll(idx, int(lag))]", "X[idx] = ctx.X[idx]")),
          ("not_cyclic", ("X[idx] = ctx.X[np.roll(idx, int(lag))]", "X[idx] = ctx.X[idx[np.clip(np.arange(len(idx)) - int(lag), 0, len(idx) - 1)]]"))]


def test_shift_honest(monkeypatch):
    check_shift(real("ctrl"), monkeypatch)


@pytest.mark.parametrize("tag,repl", SH_MUT, ids=[m[0] for m in SH_MUT])
def test_shift_mutants_caught(tag, repl, monkeypatch):
    assert caught(check_shift, mutant("ctrl", repl, tag="sh_" + tag), monkeypatch), f"мутант {tag} не пойман"


def check_lags(C, mp) -> None:
    assert C.LAGS == (252, 750) and C.N_PERM == 30, "карточка: лаг 252–750, 30 перестановок"
    cx = types.SimpleNamespace(ticker=np.array(["AAA", "BBB", "CCC", "AAA"]))
    allv = [C.draw_lags(cx, p) for p in range(30)]
    assert all(set(d) == {"AAA", "BBB", "CCC"} and all(252 <= v <= 750 for v in d.values()) for d in allv), "лаг вне 252–750 или не по бумагам"
    assert allv[3] == C.draw_lags(cx, 3), "лаги перестановки не воспроизводимы"
    assert len({tuple(d.values()) for d in allv}) > 25, "перестановки используют одни и те же лаги"


def check_p(C, mp=None) -> None:
    assert C.p_value(0.30, [0.2, 0.3, 0.4, 0.5]) == (1 + 2) / 5, "ничья D1_perm = D1_obs считается «не хуже»"
    assert C.p_value(0.10, [0.2] * 30) == 1 / 31 and C.p_value(0.5, [0.1] * 30) == 1.0


LAG_MUT = [("lags_small", ("LAGS = (252, 750)", "LAGS = (0, 5)"), check_lags), ("same_rng_every_perm", ("10_000 + perm", "10_000"), check_lags),
           ("p_strict", ("if v <= d1_obs", "if v < d1_obs"), check_p), ("p_no_plus_one", ("(1.0 + sum(", "(0.0 + sum("), check_p),
           ("p_wrong_direction", ("if v <= d1_obs", "if v >= d1_obs"), check_p), ("p_denominator", ("/ (len(d1_perm) + 1.0)", "/ len(d1_perm)"), check_p)]


def test_lags_p_honest(monkeypatch):
    check_lags(real("ctrl"), monkeypatch)
    check_p(real("ctrl"))


@pytest.mark.parametrize("tag,repl,chk", LAG_MUT, ids=[m[0] for m in LAG_MUT])
def test_lags_p_mutants_caught(tag, repl, chk, monkeypatch):
    assert caught(chk, mutant("ctrl", repl, tag="kb_" + tag), monkeypatch), f"мутант {tag} не пойман"


def check_perm_known(C, mp) -> None:
    """D1 перестановки = среднее годовых QLIKE ряда F0·множитель шага (HP, n, множитель — из несдвинутого прогона)."""
    cx = make_ctx(mp, _P(), h=5)
    calls = []

    def fake(c, sp, Y, seed, hp=None, n_fixed=None):
        calls.append((Y, seed, hp, n_fixed, c.X is not cx.X))
        i = np.flatnonzero(c.year == Y)
        return {"idx": i, "F0": np.full(len(i), 2e-4), "n": n_fixed, "hp": hp}

    mp.setattr(real("steps"), "step", fake)
    fac = {Y: 1.0 + 0.1 * (Y - 2016) for Y in range(2017, 2022)}
    got = C.perm_d1(cx, real("spec").Spec(), 0, {Y: 7 + Y % 5 for Y in fac}, {Y: {"max_depth": Y} for Y in fac}, fac)
    exp = np.mean([evalq.qlike(cx.y[cx.year == Y], 2e-4 * fac[Y]).mean() for Y in fac])
    assert np.isclose(got, exp, rtol=1e-12), "D1 перестановки ≠ среднее годовых QLIKE F0·множитель"
    assert [(c[0], c[1], c[2], c[3], c[4]) for c in calls] == [(Y, 42, {"max_depth": Y}, 7 + Y % 5, True) for Y in fac], "HP/n_fixed/сдвинутые признаки"


def test_perm_known_honest(monkeypatch):
    check_perm_known(real("ctrl"), monkeypatch)


def test_perm_known_mutant_factor_dropped_caught(monkeypatch):
    M = mutant("ctrl", ('r["F0"] * factors[Y]', 'r["F0"]'), tag="kb_no_factor")
    assert caught(check_perm_known, M, monkeypatch), "мутант «множитель уровня не применён» не пойман"


def check_kb_power(C, mp, tmp) -> None:
    """Сдвиг ломает привязку к цели: на информативном признаке D1 перестановок хуже D1 несдвинутого прогона."""
    fast_env(mp, tmp)
    cx = make_ctx(mp, _P(), h=5)
    sp, st = real("spec").Spec(), real("steps")
    trees, hps, fac = {Y: 25 for Y in range(2017, 2022)}, {Y: HP1 for Y in range(2017, 2022)}, {Y: 1.0 for Y in range(2017, 2022)}
    fr = [pd.DataFrame({"date": cx.date[r["idx"]], "ticker": cx.ticker[r["idx"]], "rv": cx.y[r["idx"]], "f": r["F0"]})
          for r in (st.step(cx, sp, Y, 42, hp=HP1, n_fixed=25) for Y in trees)]
    obs = float(evalq.d1(evalq.align({"m": pd.concat(fr, ignore_index=True)}), ["m"], tuple(trees))["m"])
    perm = [C.perm_d1(cx, sp, p, trees, hps, fac) for p in range(3)]
    assert min(perm) > obs * 1.02, f"K-b не разрушает привязку: D1_perm {perm} не хуже D1_obs {obs:.4f}"


def test_kb_power_honest(monkeypatch, tmp_path):
    check_kb_power(real("ctrl"), monkeypatch, tmp_path)


def test_kb_power_mutant_no_shift_caught(monkeypatch, tmp_path):
    M = mutant("ctrl", ("X[idx] = ctx.X[np.roll(idx, int(lag))]", "X[idx] = ctx.X[idx]"), tag="kb_no_shift")
    assert caught(check_kb_power, M, monkeypatch, tmp_path), "мутант «K-b без сдвига» не пойман"


def test_shifted_context_changes_cache_key(monkeypatch):
    cx = make_ctx(monkeypatch, _P(), h=5)
    assert real("ctrl").shifted(cx, {"AAA": 300}).key != cx.key
