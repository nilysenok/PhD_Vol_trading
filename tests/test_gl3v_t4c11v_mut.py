"""Р7-K11V, G3: подложенные ошибки (мутанты) угла В1 h22 — тест обязан падать на мутации и проходить на честной формуле (`proverka.md` п. 1, `mutations.md` строки 99–102, 142, 178, 182, 228, 230).
Мутанты — monkeypatch функций модуля на время теста (утечки нет, `monkeypatch` откатывает) или копии функции в тесте. Детектор — отдельная функция: на честном коде зелёный, на мутанте красный.
V1-M2 (κ₊↔κ₋), M3 (ASYL: m̄⁺ по всей выборке или со строкой d), M4 (ASYp: `np.roll`, сдвиг 251, сдвиг M22), M5–M7 (пул DN: t⁺ < 1.1.Y вместо t⁺ + 10, пул с текущим годом, границы κ), M8 (C1k: пул с текущим годом), M11 (к2: `np.roll` вместо блоков).
Эквивалентный мутант: старт L-BFGS-B ≠ 0 — цель выпукла по κ на [0, 1], решение то же (теста нет, ❓)."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4c11v import form11 as FO, perm11 as PM
from models_v2.gl3v.t4c9 import stupeni as ST
from tests.gl3v_t4c11v_helpers import bits, make_frame

J = lambda y: np.datetime64(f"{y}-01-01")  # noqa: E731


@pytest.fixture(scope="module")
def fr():
    return make_frame(nt=5, seed=7, w=0.4)


# ---------- детекторы (True — «честно») ----------
def det_asy_known(asy) -> bool:
    return bool(np.allclose(asy(np.array([-8.0, -8.0, -8.0]), np.array([0.6, -0.6, 0.0])), [-7.7, -8.2, -8.0]))


def det_asyl_pit(f, fn) -> bool:
    """значение строки k не влияет на ряд на строках ≤ k (PIT: m̄⁺ — только прошлые строки)."""
    base = fn(f)
    i = np.flatnonzero(f["tk"] == 1)
    i = i[np.argsort(f["d"][i])]
    k = i[400]
    pert = {**f, "l5": f["l5"].copy()}
    pert["l5"][k] += 7.0
    new = fn(pert)
    upto = i[:401]
    return bool(np.array_equal(bits(new[upto]), bits(base[upto])))


def det_asyp(f, fn) -> bool:
    """первые 252 строки бумаги — ln HS22; дальше ℓ5p = p5(i − 252) − m22(i)."""
    out = fn(f)
    for t in np.unique(f["tk"]):
        i = np.flatnonzero(f["tk"] == t)
        i = i[np.argsort(f["d"][i])]
        if not np.array_equal(bits(out[i[:252]]), bits(f["b0"][i[:252]])):
            return False
        if not np.allclose(out[i[252:]], FO.asy(f["m22"][i[252:]], f["p5"][i[:-252]] - f["m22"][i[252:]])):
            return False
    return True


def det_kappa_pit(f, walk) -> bool:
    """κ_Y не меняется от пар, закрывающихся в год Y и позже, и от строк года Y: меняем yb и ℓ5 пар с close ≥ 1.1.2020 — снимок 2020 прежний."""
    _, s0 = walk(f)
    yb, l5 = f["yb"].copy(), f["l5"].copy()
    late = np.nan_to_num((f["close"] >= J(2020)).astype(float)).astype(bool) | np.isnat(f["close"]) & (f["tp"] >= J(2020))
    yb[late] *= 5.0
    l5[late] += 1.0
    g = {**f, "yb": yb, "l5": l5}
    _, s1 = walk(g)
    a = s0.loc[s0["year"] == 2020, ["n_pool", "kappa"]].to_numpy(float)
    b = s1.loc[s1["year"] == 2020, ["n_pool", "kappa"]].to_numpy(float)
    return bool(np.allclose(a, b, equal_nan=True))


def det_bounds() -> bool:
    n = 600
    rng = np.random.default_rng(1)
    l5, off, tk = rng.normal(size=n), np.full(n, -8.0), np.arange(n) % 5
    return bool(FO.fit_kappa(np.exp(off + 3.0 * l5), off, l5, tk) <= 1.0 + 1e-9 and FO.fit_kappa(np.exp(off - 2.0 * l5), off, l5, tk) >= -1e-9)


def honest_walk(f):
    return FO.dn(f)


# ---------- честный код проходит все детекторы ----------
def test_detectors_pass_on_honest_code(fr):
    assert det_asy_known(FO.asy) and det_asyl_pit(fr, FO.asyl) and det_asyp(fr, FO.asyp) and det_kappa_pit(fr, honest_walk) and det_bounds()


# ---------- мутанты ----------
def test_mutation_kappa_plus_minus_swapped_is_caught():
    assert not det_asy_known(lambda m, l: FO.asy(m, l, kp=FO.KN, kn=FO.KP))


def test_mutation_sign_of_l5_flipped_is_caught():
    assert not det_asy_known(lambda m, l: FO.asy(m, -l))


def test_mutation_asyl_mean_over_whole_sample_is_caught(fr, monkeypatch):
    def whole(diff, tk, d, win=252, min_periods=60):
        out = np.zeros(len(diff))
        for t in np.unique(tk):
            i = tk == t
            out[i] = np.mean(diff[i])
        return out
    monkeypatch.setattr(ST, "lev_mean", whole)
    assert not det_asyl_pit(fr, FO.asyl)


def test_mutation_asyl_with_row_d_is_caught(fr, monkeypatch):
    def with_d(diff, tk, d, win=252, min_periods=60):                          # без shift(1): строка d входит в среднее
        import pandas as pd
        out = np.zeros(len(diff))
        for i in ST.order_of(tk, d):
            out[i] = pd.Series(diff[i]).rolling(win, min_periods=min_periods).mean().fillna(0.0).to_numpy()
        return out
    monkeypatch.setattr(ST, "lev_mean", with_d)
    assert not det_asyl_pit(fr, FO.asyl)


def test_mutation_asyp_through_np_roll_is_caught(fr, monkeypatch):
    def roll_shift(x, tk, d, k=252, fill=0.0):
        out = np.array(np.broadcast_to(np.asarray(fill, float), np.asarray(x).shape))
        for i in ST.order_of(tk, d):
            out[i] = np.roll(np.asarray(x, float)[i], k)                      # перенос с конца ряда в начало
        return out
    monkeypatch.setattr(ST, "shifted", roll_shift)
    assert not det_asyp(fr, FO.asyp)


def test_mutation_asyp_shift_251_is_caught(fr, monkeypatch):
    real = ST.shifted
    monkeypatch.setattr(ST, "shifted", lambda x, tk, d, k=252, fill=0.0: real(x, tk, d, 251, fill))
    assert not det_asyp(fr, FO.asyp)


def test_mutation_asyp_shifts_m22_instead_of_p5_is_caught(fr, monkeypatch):
    monkeypatch.setattr(FO, "shifted_l5", lambda f: f["p5"] - ST.shifted(f["m22"], f["tk"], f["d"], 252, fill=np.nan))
    assert not det_asyp(fr, FO.asyp)


def test_mutation_pool_by_t_plus_instead_of_t_plus_10_is_caught(fr):
    mut = lambda f: FO.walk_kappa(f, f["yb"], f["tp"], f["l5"])                 # пул по дате t⁺ (close := t⁺)
    assert det_kappa_pit(fr, mut) is False or mut(fr)[1]["n_pool"].iloc[1] != honest_walk(fr)[1]["n_pool"].iloc[1]
    assert mut(fr)[1]["n_pool"].iloc[1] > honest_walk(fr)[1]["n_pool"].iloc[1]  # пул шире честного: пары, чьё окно ȳ ещё не закрыто


def test_mutation_pool_with_current_year_is_caught(fr):
    mut = lambda f: FO.walk_kappa(f, f["yb"], f["close"], f["l5"], pool_lt=lambda Y: J(Y + 1))
    assert not det_kappa_pit(fr, mut)


def test_mutation_pool_whole_dev_is_caught(fr):
    mut = lambda f: FO.walk_kappa(f, f["yb"], f["close"], f["l5"], pool_lt=lambda Y: J(2100))
    assert not det_kappa_pit(fr, mut)


def test_mutation_kappa_bounds_removed_is_caught(monkeypatch):
    real = FO.fit_kappa
    monkeypatch.setattr(FO, "fit_kappa", lambda yt, off, l5, tk, cap=(0.0, 1.0): real(yt, off, l5, tk, (-50.0, 50.0)))
    assert not det_bounds()


def test_mutation_c1k_pool_with_current_year_is_caught(fr):
    def mut(f):
        out = f["b0"].copy()
        for Y in FO.years_of(f):
            pool = f["tp"] < J(Y + 1)                                           # текущий год в пуле
            rows = FO._rows(f, Y)
            for t in np.unique(f["tk"][pool]):
                mu = float(f["p5"][pool & (f["tk"] == t)].mean())
                r = rows & (f["tk"] == t)
                out[r] = FO.asy(f["m22"][r], mu - f["m22"][r])
        return out

    def det(fn) -> bool:
        base = fn(fr)
        pert = {**fr, "p5": fr["p5"].copy()}
        pert["p5"][(fr["d"] >= J(2019)) & (fr["d"] < J(2019) + 250)] += 0.5       # строки 2019 года с t⁺ внутри 2019 года
        pert["l5"] = pert["p5"] - pert["m22"]
        rows = (fr["d"] >= J(2019)) & (fr["d"] < J(2020))                         # год 2019 не должен видеть p5 строк своего же года (пул — t⁺ < 1.1.2019)
        return bool(np.array_equal(bits(fn(pert)[rows]), bits(base[rows])))
    assert det(FO.c1k) and not det(mut)


def test_mutation_c2k_np_roll_instead_of_blocks_is_caught(fr, monkeypatch):
    def det() -> bool:
        a, b = PM.perm_l5(fr["l5"], fr["tk"], 1), PM.perm_l5(fr["l5"], fr["tk"], 2)
        same_multiset = all(np.array_equal(np.sort(a[fr["tk"] == t]), np.sort(fr["l5"][fr["tk"] == t])) for t in np.unique(fr["tk"]))
        return bool(same_multiset and not np.array_equal(a, b) and not np.array_equal(a, fr["l5"]))
    assert det()
    monkeypatch.setattr(PM, "perm_l5", lambda l5, tk, seed, blk=22: np.roll(np.asarray(l5, float), 22 * seed))   # один поток на все бумаги: значения уходят между бумагами
    assert not det()


def test_perm_blocks_are_22_rows_inside_one_ticker(fr):
    p = PM.perm_l5(fr["l5"], fr["tk"], 3)
    for t in np.unique(fr["tk"]):
        i = np.flatnonzero(fr["tk"] == t)
        i = i[np.argsort(fr["d"][i])]
        x, y = fr["l5"][i], p[i]
        pos = np.array([int(np.flatnonzero(x == v)[0]) for v in y])                 # откуда взято каждое значение (значения различны)
        breaks = np.flatnonzero(np.diff(pos) != 1)
        assert sorted(pos) == list(range(len(i)))                                    # перестановка внутри бумаги: каждое значение ровно раз
        assert 0 < len(breaks) <= len(i) // PM.BLOCK                                 # внутри блока порядок сохранён: разрывов не больше числа блоков
        assert all(pos[b + 1] % PM.BLOCK == 0 for b in breaks if pos[b + 1] + PM.BLOCK <= len(i))   # новый блок начинается с границы блока источника
