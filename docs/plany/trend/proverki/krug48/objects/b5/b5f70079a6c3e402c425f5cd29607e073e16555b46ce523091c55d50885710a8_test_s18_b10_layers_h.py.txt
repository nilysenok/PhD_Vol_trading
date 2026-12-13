"""S-B10-IMPL-1 (Ж-260), тестировщик: детекторы для `b10_layers` (Н5, Н7, ветка при b = 0, β по gap, PIT-префикс). Список замечаний: на честном коде пуст, на мутанте — нет. Только чтение боевых рядов."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from models_v2.s16 import x1_w3_core as XC
from models_v2.s18 import cm_layers as CL
from models_v2.s18 import r_loss as RL

ROOT = XC.ROOT
B0 = np.zeros(2)


@functools.lru_cache(maxsize=1)
def inputs():
    return CL.inputs()


@functools.lru_cache(maxsize=None)
def c_of(name: str) -> np.ndarray:
    x, _ = inputs()
    if name == "cfg8":
        return x["C"].to_numpy(float)
    f = {"rck": "R/rck.parquet", "rcd": "RD/rcd.parquet"}[name]
    return pd.read_parquet(ROOT / "data/regen/harj_struct" / f)["C"].to_numpy(float)


@functools.lru_cache(maxsize=None)
def ref_layers(name: str) -> pd.DataFrame:
    x, gap = inputs()
    return CL.layers(x, c_of(name), gap)


def same(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True))


def nest_problems(BL) -> list:
    """Н5: layers(·, b ≡ 0) = cm_layers.layers побитно для C ∈ {cfg8, rck.C, rcd.C}; π^base = π̃ = π."""
    x, gap = inputs()
    bad = []
    for name in ("cfg8", "rck", "rcd"):
        got, ref = BL.layers(x, c_of(name), gap, np.zeros((len(x), 2))), ref_layers(name)
        for a, b, lab in (("pi_base", "pi", "π^base"), ("pi", "pi", "π̃"), ("X1", "X1_V", "X1"), ("F", "F", "F"), ("beta_gap", "beta_gap", "β")):
            bad += ["Н5 %s: %s ≠ cm_layers" % (name, lab)] * (not same(got[a], ref[b]))
        bad += ["Н5 %s: refit_date" % name] * (not got["refit_date"].equals(ref["refit_date"]))
    return bad


def recursion_problems(BL) -> list:
    """Н7: π^base не зависит от b (b = (0,7; −1,2) во всех днях); π̃, X1 при этом меняются."""
    x, gap = inputs()
    c = c_of("rck")
    a, b = BL.layers(x, c, gap, np.zeros((len(x), 2))), BL.layers(x, c, gap, np.tile([0.7, -1.2], (len(x), 1)))
    bad = ["Н7: π^base зависит от b"] * (not same(a["pi_base"], b["pi_base"]))
    return bad + ["b не двигает π̃ или X1"] * (same(a["pi"], b["pi"]) or same(a["X1"], b["X1"]))


def calib_problems(BL) -> list:
    """calib: b = 0 — π побитно (в том числе на реальных π X1: expit(logit π) ≠ π на 39 датах); иначе expit(logit π + b_s); ветка по b_{s_d}, не по ряду."""
    x, _ = inputs()
    pi_real, s_real = x["pi"].to_numpy(float), x["s"].to_numpy(int)
    rng = np.random.default_rng(7)
    pi, s = np.clip(rng.random(4000), 1e-6, 1 - 1e-6), rng.integers(0, 2, 4000)
    bad = []
    for lab, p, ss in (("реальные π", pi_real, s_real), ("случайные π", pi, s)):
        bad += ["calib(%s, b=0) ≠ π побитно" % lab] * (not same(BL.calib(p, ss, np.zeros(2)), p))
    bad += ["expit(logit π) = π на всех реальных π (факт спецификации: 39 расхождений)"] * (int((expit(logit(pi_real)) != pi_real).sum()) != 39)
    b = np.array([0.0, 1.3])         # b_0 = 0: дни состояния 0 — π побитно; состояния 1 — сдвиг
    got = BL.calib(pi, s, b)
    bad += ["ветка по b_s: дни состояния 0 при b_0 = 0 не побитно π"] * (not same(got[s == 0], pi[s == 0]))
    bad += ["сдвиг состояния 1 ≠ expit(logit π + b_1)"] * (not np.allclose(got[s == 1], expit(logit(pi[s == 1]) + 1.3), rtol=1e-14, atol=0))
    bd = np.tile([-0.7, 0.4], (4000, 1))         # b_day (n, 2): b месяца каждого дня
    bad += ["calib при b_day (n, 2)"] * (not np.allclose(BL.calib(pi, s, bd), expit(logit(pi) + np.where(s == 1, 0.4, -0.7)), rtol=1e-14, atol=0))
    return bad


def state_problems(BL) -> list:
    """state: π = π^base, ln B, βg = β·1[gap = 1, refit ≠ NaT]; над cfg8 при b = 0 совпадает с level_arrays('CK') побитно (архив = собственное состояние)."""
    x, gap = inputs()
    lay = BL.layers(x, c_of("cfg8"), gap, np.zeros((len(x), 2)))
    st, lv = BL.state(lay, gap), RL.level_arrays("CK")
    bad = ["state.%s ≠ level_arrays" % a for a in ("pi", "lnb", "bg") if not same(getattr(st, a), getattr(lv, a))]
    on = (np.asarray(gap) == 1) & lay["refit_date"].notna().to_numpy()
    bad += ["β ненулевая вне gap = 1 / refit ≠ NaT"] * bool((st.bg[~on] != 0).any())
    bad += ["β на gap = 1 пропала"] * (not same(st.bg[on], lay["beta_gap"].to_numpy(float)[on]))
    mini = pd.DataFrame(dict(pi_base=[0.4, 0.5, 0.6, 0.7], B=[1.0, 2.0, 3.0, 4.0], beta_gap=[0.2, 0.3, 0.4, 0.5],
                             refit_date=pd.to_datetime(["2020-01-01", None, "2020-01-01", "2020-01-01"])))
    m = BL.state(mini, np.array([1, 1, 0, 1]))
    bad += ["state на известном ответе: bg = %s" % m.bg] * (not same(m.bg, [0.2, 0.0, 0.0, 0.5]))
    return bad + ["state: π / ln B"] * (not (same(m.pi, mini["pi_base"]) and same(m.lnb, np.log(mini["B"]))))


def pit_problems(BL) -> list:
    """Порча C и b на днях ≥ D и RV пар с t⁺ > D не меняет π^base, π̃, X1, F, β на днях < D (≤ D для RV) — побитно; 3 месяца."""
    x, gap = inputs()
    c, n = c_of("rck"), len(x)
    rng, bad = np.random.default_rng(3), []
    base = BL.layers(x, c, gap, np.zeros((n, 2)))
    for D in ("2020-07-02", "2023-02-01", "2025-08-01"):
        i = int(np.searchsorted(pd.DatetimeIndex(x["d"]), pd.Timestamp(D)))
        c2, b2 = c.copy(), np.zeros((n, 2))
        c2[i:] *= np.exp(0.2 * rng.normal(size=n - i))
        b2[i:] = rng.normal(size=(n - i, 2))
        got = BL.layers(x, c2, gap, np.where(np.arange(n)[:, None] >= i, b2, 0.0))
        for k in ("pi_base", "pi", "X1", "F", "beta_gap"):
            bad += ["PIT (C, b ≥ %s): %s на днях < D" % (D, k)] * (not same(got[k][:i], base[k][:i]))
        x2 = x.copy()
        x2["rv"] = np.where(pd.DatetimeIndex(x["t_plus"]) > pd.Timestamp(D), 7.0 * x["rv"].to_numpy(float), x["rv"].to_numpy(float))
        got = BL.layers(x2, c, gap, np.zeros((n, 2)))
        for k in ("pi_base", "beta_gap"):
            bad += ["PIT (RV t⁺ > %s): %s на днях ≤ D" % (D, k)] * (not same(got[k][: i + 1], base[k][: i + 1]))
    return bad
