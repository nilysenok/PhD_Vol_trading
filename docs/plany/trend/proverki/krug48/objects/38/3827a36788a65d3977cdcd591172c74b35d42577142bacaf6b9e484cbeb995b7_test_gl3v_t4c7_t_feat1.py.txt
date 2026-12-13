"""Тестировщик C7, лист T: блоки h1 (`feat_h1`) и общие контроли (сдвиг 252, перестановка блоков, стандартизация). Мутанты карточек: h1 № 6, 10, 11, 12, 13, 14 (часть: функции контролей),
h5 № 15, 22, h22 № 11, 13. Известные ответы считаются независимо, на малых синтетических панелях."""
from __future__ import annotations

from bisect import bisect_left, bisect_right, insort

import numpy as np
import pandas as pd
import pytest

import test_gl3v_t4c7_t_mut as MU
from models_v2.gl3v.t4c7 import feat_h1 as FE, feat_h22 as F22, feat_h5 as F5, lin as LN

N = 8
DATES = pd.bdate_range("2018-01-01", periods=N)


def surprise_frame():
    """Одна бумага: строка ядра d имеет цель y_d = RV дня d+1 (t⁺ = d + 1) и прогноз lk_d, выпущенный в d."""
    y = np.exp(np.arange(1.0, N))
    fr = pd.DataFrame({"ticker": "A", "date": DATES[:-1], "tp": DATES[1:], "y": y, "lk": 0.1 * np.arange(1.0, N)})
    store = pd.DataFrame({"ticker": "A", "date": DATES, "xD": 10.0 + np.arange(N), "z2": 20.0 + np.arange(N), "z3": 30.0 + np.arange(N), "xWs": 40.0 + np.arange(N)})
    rv = pd.DataFrame({"ticker": "A", "date": DATES, "rv": np.r_[1.0, y]})          # RV дня d: RV_1 = y_0 (цель строки d − 1)
    return fr, store, rv


def z1_known_answer():
    fr, store, rv = surprise_frame()
    B = FE.blocks(fr, store, rv)
    assert np.isnan(B["z1"].iloc[0])                                                  # первая строка: прогноза, выпущенного накануне, нет
    exp = np.log(fr["y"].to_numpy()[:-1]) - fr["lk"].to_numpy()[:-1]                  # z1_d = ln RV_d − ln F⁰, выпущенный в d − 1
    assert np.allclose(B["z1"].to_numpy()[1:], exp, rtol=0, atol=1e-12)


def surprise_core_of_day_d(fr):
    """Мутант: z1_d = ln RV_d − ln F⁰_{d|d} (ядро, выпущенное в самый день d, т. е. прогноз на d + 1)."""
    z = np.log(fr["y"].shift(1)) - fr["lk"]
    return pd.DataFrame({"ticker": fr["ticker"].to_numpy(), "date": fr["date"].to_numpy(), "z1": z.to_numpy()})


def test_t11_z1_is_rv_of_d_over_core_released_in_d_minus_1_h1_n10():
    """Мутанты: z1 датируется днём строки (RV дня d + 1 в сюрпризе дня d); ядро берётся выпущенное в d, а не d − 1."""
    MU.caught(z1_known_answer, (FE, "surprise", ('"date": fr["tp"].to_numpy()', '"date": fr["date"].to_numpy()')))
    MU.caught(z1_known_answer, (FE, "surprise", surprise_core_of_day_d))


def store_known_answer():
    fr, store, rv = surprise_frame()
    B = FE.blocks(fr, store, rv)
    for col, src in (("er", "xD"), ("z2", "z2"), ("z3", "z3"), ("ws", "xWs")):
        assert np.array_equal(B[col].to_numpy(), store[src].to_numpy()[:-1])         # строка склада той же даты d
    bad = store.assign(**{c: np.where(store["date"] > DATES[3], 1e6, store[c]) for c in ("xD", "z2", "z3", "xWs")})
    B2 = FE.blocks(fr, bad, rv)
    for col in ("er", "z2", "z3", "ws"):
        assert np.array_equal(B[col].to_numpy()[:4], B2[col].to_numpy()[:4])         # порча склада после d не меняет блоки дней ≤ d


def test_t12_store_blocks_from_row_of_day_d_not_d_plus_1_h1_n11():
    """Мутант: xD, z2, z3, xWs берутся из строки склада дня d + 1 (ключ слияния — t⁺ строки)."""
    MU.caught(store_known_answer, (FE, "blocks", ('key = fr[["ticker", "date"]]', 'key = fr[["ticker", "tp"]].rename(columns={"tp": "date"})')))


def pit_inclusive(v, min_hist=FE.MIN_HIST):
    out, seen = np.full(len(v), 0.5), []
    for i, x in enumerate(np.asarray(v, float)):
        if not np.isfinite(x):
            continue
        insort(seen, float(x))                                                         # день d входит в окно сравнения
        n = len(seen)
        if n > min_hist:
            out[i] = (bisect_left(seen, x) + 0.5 * (bisect_right(seen, x) - bisect_left(seen, x))) / n
    return out


def pit_whole_sample(v, min_hist=FE.MIN_HIST):
    v = np.asarray(v, float)
    out = np.full(len(v), 0.5)
    s = np.sort(v[np.isfinite(v)])
    for i in range(min_hist, len(v)):
        out[i] = (bisect_left(s, v[i]) + 0.5 * (bisect_right(s, v[i]) - bisect_left(s, v[i]))) / len(s)
    return out


M = 320


def rv_panel(v):
    return pd.DataFrame({"ticker": "A", "date": pd.bdate_range("2017-01-02", periods=M), "rv": v})


def percentile_known_answer():
    up, down = np.arange(1.0, M + 1), np.arange(float(M), 0.0, -1.0)
    for v, want in ((up, 1.0), (down, 0.0)):                                          # растущий ряд: все прошлые строго меньше → r = 1; убывающий → 0
        r = FE.percentile_table(rv_panel(v))["r"].to_numpy()
        assert np.all(r[:FE.MIN_HIST] == 0.5) and np.all(r[FE.MIN_HIST:] == want)
    w = np.r_[np.full(4, np.nan), np.convolve(up, np.ones(5) / 5, "valid")]          # r^w (h5): среднее за 5 сессий, растёт
    rt = F5.rw_pct(rv_panel(up))["rt"].to_numpy()
    assert np.all(rt[:4 + FE.MIN_HIST] == 0.0) and np.all(rt[4 + FE.MIN_HIST:] == 0.5) and len(w) == M


@pytest.mark.parametrize("mut", [pit_inclusive, pit_whole_sample], ids=["with_day_d", "whole_sample"])
def test_t13_percentile_excludes_day_d_and_future_h1_n12_h5_n22(mut):
    """Мутанты: r с днём d в окне сравнения; r по всей выборке (для r и r^w — одна `pit_pct`)."""
    MU.caught(percentile_known_answer, (FE, "pit_pct", mut))


def shift_known_answer():
    X = np.column_stack([np.arange(600.0), -np.arange(600.0)])
    tk = np.repeat([0, 1], 300)
    fns = {"feat_h1.shift_block": lambda: FE.shift_block(X, tk), "feat_h5.shift252": lambda: F5.shift252(X, tk), "feat_h22.shift252": lambda: F22.shift252(X, tk)}
    for name, f in fns.items():
        out = f()
        for t in (0, 1):
            i = np.flatnonzero(tk == t)
            assert np.isnan(out[i[:252]]).all(), f"{name}: первые 252 сессии не NaN (перенос с конца ряда?)"
            assert np.array_equal(out[i[252:]], X[i[:-252]]), f"{name}: сдвиг не на 252 сессии"
    assert FE.SHIFT == 252 and np.isnan(FE.shift_block(X[:100], tk[:100], 252)).all()


def test_t14_shift_is_252_sessions_without_wraparound_h1_n13_h5_n15_h22_n11():
    """Мутанты: сдвиг через `np.roll` (перенос с конца); на 251 сессию — в общей функции и в обёртках h5 / h22."""
    MU.caught(shift_known_answer, (FE, "shift_block", ("out[i[k:]] = X[i[:-k]]", "out[i] = np.roll(X[i], k, axis=0)")))
    MU.caught(shift_known_answer, (FE, "shift_block", ("k: int = SHIFT", "k: int = 251")))
    MU.caught(shift_known_answer, (F5, "shift252", ("tk, 252)", "tk, 251)")))
    MU.caught(shift_known_answer, (F22, "shift252", ("tk, 252)", "tk, 251)")))


def blocks_of_source(out, X, blk):
    """Каждый блок вывода длины blk — непрерывный отрезок источника, начинающийся с кратной blk позиции; -> позиции источников блоков."""
    starts = []
    for s in range(0, len(out), blk):
        k = min(blk, len(out) - s)
        j = int(np.flatnonzero(X[:, 0] == out[s, 0])[0])
        assert j % blk == 0 and np.array_equal(out[s:s + k], X[j:j + k])
        starts.append(j)
    return starts


def perm_known_answer():
    n = 330                                                                            # 5 блоков по 66 = 15 блоков по 22
    X = np.column_stack([np.arange(2.0 * n), np.arange(2.0 * n) * 3])
    tk = np.repeat([0, 1], n)
    for fn, blk in ((lambda: F22.perm66(X, tk, 7), 66), (lambda: F5.perm22(X, tk, 7), 22)):
        out = fn()
        for t in (0, 1):
            i = np.flatnonzero(tk == t)
            assert sorted(out[i, 0]) == sorted(X[i, 0])                               # бумаги не смешиваются, строки не теряются
            st = blocks_of_source(out[i], X[i], blk)
            assert st != sorted(st) and len(set(st)) == len(st)                       # порядок блоков изменён
            if blk == 22:
                trip = [(st[k], st[k + 1], st[k + 2]) for k in range(0, 12, 3)]
                assert any(b - a != 22 or c - b != 22 for a, b, c in trip)              # блоки по 22 переставляются независимо (не блоками по 66)


def test_t15_perm_blocks_66_for_h22_and_22_for_h5_h22_n13():
    """Мутанты: к2 блоками по 22 вместо 66 (h22 № 13); блоками по 66 вместо 22 (h5/h1)."""
    MU.caught(perm_known_answer, (F22, "perm66", ("seed, BLK)", "seed, 22)")))
    MU.caught(perm_known_answer, (F5, "perm22", ("seed, 22)", "seed, 66)")))


def standardize_known_answer():
    rng = np.random.default_rng(0)
    tk = np.repeat([0, 1], 80)
    X = np.column_stack([np.r_[rng.normal(0, 1, 80), rng.normal(500, 40, 80)], np.zeros(160)])
    mask = np.tile(np.arange(80) < 60, 2)
    out = FE.standardize(X, tk, mask, n_std=1)
    for t in (0, 1):
        i, m = np.flatnonzero(tk == t), np.flatnonzero((tk == t) & mask)
        exp = np.clip((X[i, 0] - X[m, 0].mean()) / X[m, 0].std(ddof=1), -4, 4)
        assert np.allclose(out[i, 0], exp, rtol=0, atol=1e-12)                       # статистики T_i своей бумаги, ddof = 1, ±4
    st = LN.std_stats(X, tk)
    for t in (0, 1):
        x = X[tk == t, 0]
        assert st[t][0][0] == pytest.approx(x.mean()) and st[t][1][0] == pytest.approx(x.std(ddof=1))


def standardize_pooled(X, tk, mask_T, n_std=None):
    X = np.asarray(X, float)
    k = X.shape[1] - 1 if n_std is None else n_std
    out = np.where(np.isfinite(X), X, 0.0)
    for j in range(k):
        m = mask_T & np.isfinite(X[:, j])
        s = X[m, j].std(ddof=1)
        out[:, j] = np.clip((X[:, j] - X[m, j].mean()) / s, -4, 4) if s > 0 else 0.0
    return out


def test_t16_standardization_by_own_ticker_on_T_only_h1_n6():
    """Мутанты: x̃ стандартизован по пулу 17 бумаг; по всей выборке бумаги вместо T_i; в LIN статистики по всем бумагам."""
    MU.caught(standardize_known_answer, (FE, "standardize", standardize_pooled))
    MU.caught(standardize_known_answer, (FE, "standardize", ("mask_T[i] & np.isfinite(X[i, j])", "np.isfinite(X[i, j])")))
    MU.caught(standardize_known_answer, (LN, "std_stats", ("x = X[tk == u]", "x = X")))
