"""Р7-K10, K10-0/K10-4: признаки (`feat10`) — PIT и известный ответ; перестановки к2 (`perm10`); перечень пар (`ladder10`). Синтетика; боевых данных и реестра не касается. Мутации — в памяти (monkeypatch)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c10 import feat10 as FE, ladder10 as LD, perm10 as PM, stat10 as S


def mk(nt=2, n=400, seed=2):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2019-01-01", periods=n)
    P, M = [], []
    for t in range(nt):
        rv = np.exp(-8 + rng.normal(0, 0.3, n))
        P.append(pd.DataFrame({"date": cal, "ticker": f"T{t}", "rv": rv, "rsv_neg": rv * rng.uniform(0.3, 0.6, n), "rv_morning": rv * 0.3, "rv_evening": rv * 0.2, "bv": rv * rng.uniform(0.7, 1, n),
                               "rskew": rng.normal(size=n), "close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), "volume": rng.uniform(1e5, 2e5, n)}))
        M.append(pd.DataFrame({"date": cal, "ticker": f"T{t}", **{c: rng.normal(size=n) for c in FE.M10_COLS}}))
    return pd.concat(P, ignore_index=True), pd.concat(M, ignore_index=True)


def pit_ok(fn=FE.build):
    p, m = mk()
    base = fn(p, m)
    cut = pd.Timestamp("2019-10-01")
    q, w = p.copy(), m.copy()
    fu = q["date"] > cut                                               # меняем все данные ПОСЛЕ дня cut
    for c in ("rv", "rsv_neg", "rv_morning", "rv_evening", "bv", "rskew", "close", "volume"):
        q.loc[fu, c] = q.loc[fu, c] * 3.0
    for c in FE.M10_COLS:
        w.loc[w["date"] > cut, c] += 5.0
    new = fn(q, w)
    k = base["date"] <= cut
    return bool(np.allclose(base.loc[k, FE.NEW].to_numpy(float), new.loc[k, FE.NEW].to_numpy(float), equal_nan=True))


def test_features_pit_future_does_not_change_day_d():
    assert pit_ok()


def test_mutation_features_of_next_day_caught():
    def mutant(p, m):
        f = FE.build(p, m)
        f[FE.NEW] = f.groupby("ticker")[FE.NEW].shift(-1)               # признаки дня d + 1 в строке d
        return f
    assert not pit_ok(mutant)


def test_feature_known_answer():
    p, m = mk(nt=1, n=60)
    f = FE.build(p, m)
    lc = np.log(p["close"].to_numpy())
    assert np.allclose(f["r5"].to_numpy()[5:], (lc[5:] - lc[:-5]))
    assert np.allclose(f["rn5"].to_numpy()[5:], np.minimum(lc[5:] - lc[:-5], 0))
    assert np.allclose(f["neg_sh"], p["rsv_neg"] / p["rv"])
    assert np.allclose(f["bv_rv"], np.log(p["bv"] / p["rv"]))
    assert np.isnan(f["r22"].to_numpy()[:22]).all() and np.isfinite(f["r22"].to_numpy()[22:]).all()
    assert len(FE.INT_COLS) == 23 and len(FE.NEW) == 21 and len(FE.HG_COLS) == 13 and FE.HG_COLS[-1] == "rskew"


# ---- перестановки ----
def test_perm_rows_blocks_same_for_all_columns_and_no_roll():
    tk = np.repeat([0, 1], 110)                                          # 5 полных блоков по 22 на бумагу
    X = np.column_stack([np.arange(220.0), -np.arange(220.0)])
    Xp = PM.perm_rows(X, tk, 3)
    assert np.array_equal(Xp[:, 0], -Xp[:, 1])                          # столбцы переставлены одинаково
    for t in (0, 1):
        a, b = X[tk == t, 0], Xp[tk == t, 0]
        assert sorted(a) == sorted(b) and not np.array_equal(a, b)      # то же множество внутри бумаги, порядок иной
        assert (np.diff(b[:22]) == 1).all()                              # внутри блока порядок сохранён
        assert not np.array_equal(b, np.roll(a, 22 * 2))                 # не циклический сдвиг
    assert np.array_equal(Xp, PM.perm_rows(X, tk, 3)) and not np.array_equal(Xp, PM.perm_rows(X, tk, 4))


def test_perm_diff_keeps_support_and_permutes_only_residual():
    tk = np.repeat([0, 1], 100)
    b0 = np.linspace(-9, -7, 200)
    dirv = b0 + np.arange(200.0) * 1e-3
    out = PM.perm_diff(dirv, b0, tk, 5)
    assert np.allclose(sorted((out - b0)[tk == 0]), sorted((dirv - b0)[tk == 0]))


def test_c2k_p_formula_and_counts():
    assert PM.n_perm(1, "INT") == 99 and PM.n_perm(1, "HG") == 19 and PM.n_perm(1, "F1") == 19 and PM.n_perm(22, "HD22") == 99
    sc = iter([0.30, 0.31, 0.32, 0.20])
    out = PM.c2k(lambda sd: {"m17": next(sc), "d1": 0.0}, {"m17": 0.25, "d1": 0.0}, 4)
    assert out["n_le"] == 1 and abs(out["p"] - 2 / 5) < 1e-15 and out["seeds"] == [1, 2, 3, 4] and out["block"] == 22


# ---- лестница и N ----
def test_ladder_counts_and_cycle_n():
    assert {h: len(LD.IDS[h]) for h in LD.HS} == {1: 17, 5: 1, 22: 9} and len(LD.all_registered()) == 27
    assert LD.n_comparisons() == 22 and LD.n_comparisons() == sum(1 for h in LD.HS for i in LD.IDS[h] if i not in ("B0", "G"))
    assert all(LD.pid(h, i).startswith(f"T4C10H{h}.") for h in LD.HS for i in LD.IDS[h])
    assert all(i in LD.IDS[h] for h in LD.CTLS for st, (b, cs) in LD.CTLS[h].items() for i in (st, b, *cs))
    assert LD.ORDER[1] == ("F1", "HG", "INT") and "K1" not in LD.IDS[1] and "K" not in LD.IDS[22]


def test_holm_n_is_cycle_n_not_rows():
    ps = {"a": 0.01, "b": 0.02, "c": 0.5}
    h = S.holm(ps, 22)
    assert abs(h["a"] - 0.22) < 1e-12 and abs(h["b"] - 0.42) < 1e-12 and h["c"] <= 1.0
    assert S.holm(ps, 3)["a"] < h["a"]                                   # N = число строк (мутант) даёт меньшую поправку


def test_compare_sign_and_mde(monkeypatch):
    rng = np.random.default_rng(1)
    nt, m = 17, 300
    n = nt * m
    key = pd.DataFrame({"date": np.tile(pd.bdate_range("2018-01-02", periods=m), nt), "ticker": np.repeat([f"T{i:02d}" for i in range(nt)], m)})
    key["y"] = np.exp(-8 + rng.normal(0, 0.3, n))
    key["tp"] = key["date"] + pd.offsets.BDay(1)
    base = np.log(key["y"].to_numpy()) + rng.normal(0, 0.5, n)
    better = np.log(key["y"].to_numpy()) + rng.normal(0, 0.1, n)
    r = S.compare(key, 1, base, better)
    assert r["adv"] > 0 and r["m17_alt"] < r["m17_base"] and r["p_dm"] < 0.01 and r["mde_pct"] > 0
    r2 = S.compare(key, 1, better, base)
    assert r2["adv"] < 0 and r2["p_dm"] > 0.9
