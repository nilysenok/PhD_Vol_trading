"""Р7-K11V, K11V1-1: ряды ступеней S1 (ASY½), S2 (TS0-DN) и контролей угла В1 (карточка `C11_CARD_h22_V1.md`, разд. 3, 6) — чистые функции на ln-рядах кадра `kadr11.frame`. Реестра и диска здесь нет.

S1 ASY: ln F = ln M22 + ½·max(ℓ5, 0) + ⅓·min(ℓ5, 0), ℓ5 = ln P5½(d) − ln M22(d); параметров нет; κ₊ = κ₋ = ⅓ ⇒ HS22; ℓ5 ≡ 0 ⇒ M22.
 ASYL — «тот же уровень»: ln HS22 + (½ − ⅓)·m̄⁺_i(d), m̄⁺ — среднее max(ℓ5, 0) по 252 прошлым строкам бумаги (строки < d, минимум 60, иначе 0; y не используется).
 ASYp — плацебо: ℓ5p = ln P5½(d − 252 сессии бумаги) − ln M22(d), сдвиг без переноса (`stupeni.shifted`, не `np.roll`), первые 252 строки — ln HS22.
 ASYs — симметричный: ln M22 + κ̄_Y·ℓ5, κ̄_Y = ⅓ + ⅙·доля(ℓ5 > 0) пула t⁺ < 1.1.Y; нет пула (2017) — ln HS22.
S2 DN: ln F = ln M22 + κ_Y·ℓ5; κ_Y = argmin_{κ ∈ [0, 1]} Σ w·QLIKE(ȳ₁₀, ln M22 + κ·ℓ5) по парам пула Y (w = 1/n_бумаги в пуле, М17-агрегация); пул Y — пары с датой строки t⁺ + 10 < 1.1.Y («закрыто + k»), конечными ȳ и ℓ5;
 решатель — L-BFGS-B по κ с границами [0, 1], аналитический градиент ∂Q/∂η = 1 − ȳ·e^{−η}, старт κ = 0 (эталон — `V1/diag/v3_fit.py::fit_lin`); переоценка раз в год, 1 января Y; пула нет (2017) — ln HS22.
 DN0 — та же процедура по y22 (пул t⁺ < 1.1.Y); DNp — ℓ5 заменён на ℓ5p (как ASYp), κ выбирается заново; строки без ℓ5p — ln HS22.
C1k (к1): ASY с P5½, замененным безусловным средним ln P5½ бумаги по пулу года (t⁺ < 1.1.Y); нет пула бумаги — ln HS22.
Ничего не пишет."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from models_v2.gl3v.t4c9 import stupeni as ST

KP, KN = 0.5, 1.0 / 3.0
SHIFT = 252
K_WINDOW = 10


def asy(m22, l5, kp: float = KP, kn: float = KN) -> np.ndarray:
    l5 = np.asarray(l5, float)
    return np.asarray(m22, float) + kp * np.maximum(l5, 0.0) + kn * np.minimum(l5, 0.0)


def asyl(fr: dict) -> np.ndarray:
    """ASYL: ln HS22 + (κ₊ − ⅓)·m̄⁺ (m̄⁺ по строкам бумаги строго раньше d, минимум 60 значений, иначе 0)."""
    return fr["b0"] + (KP - KN) * ST.lev_mean(np.maximum(fr["l5"], 0.0), fr["tk"], fr["d"])


def shifted_l5(fr: dict) -> np.ndarray:
    """ℓ5p = ln P5½ строки d − 252 сессий бумаги − ln M22(d); первые 252 строки бумаги — NaN."""
    return ST.shifted(fr["p5"], fr["tk"], fr["d"], SHIFT, fill=np.nan) - fr["m22"]


def asyp(fr: dict) -> np.ndarray:
    l5p = shifted_l5(fr)
    return np.where(np.isfinite(l5p), asy(fr["m22"], l5p), fr["b0"])


def years_of(fr: dict) -> range:
    return range(2017, int(fr["key"]["date"].max().year) + 1)


def _jan(Y: int) -> np.datetime64:
    return np.datetime64(f"{Y}-01-01")


def _rows(fr: dict, Y: int) -> np.ndarray:
    return (fr["d"] >= _jan(Y)) & (fr["d"] < _jan(Y + 1))


def asys(fr: dict) -> np.ndarray:
    out = fr["b0"].copy()
    for Y in years_of(fr):
        pool = fr["tp"] < _jan(Y)
        if not pool.any():
            continue
        kb = KN + (KP - KN) * float(np.mean(fr["l5"][pool] > 0))
        rows = _rows(fr, Y)
        out[rows] = (fr["m22"] + kb * fr["l5"])[rows]
    return out


def c1k(fr: dict) -> np.ndarray:
    out = fr["b0"].copy()
    for Y in years_of(fr):
        pool = fr["tp"] < _jan(Y)
        rows = _rows(fr, Y)
        for t in np.unique(fr["tk"][pool]):
            mu = float(fr["p5"][pool & (fr["tk"] == t)].mean())
            r = rows & (fr["tk"] == t)
            out[r] = asy(fr["m22"][r], mu - fr["m22"][r])
    return out


def weights(tk) -> np.ndarray:
    n = np.bincount(tk)
    w = 1.0 / n[tk]
    return w / w.sum()


def fit_kappa(yt, off, l5, tk, cap: tuple = (0.0, 1.0)) -> float:
    """κ ∈ [cap] — минимум М17-взвешенной QLIKE(yt, off + κ·l5); аналитический градиент, L-BFGS-B, старт κ = 0 (в пределах границ)."""
    yt, off, l5 = np.asarray(yt, float), np.asarray(off, float), np.asarray(l5, float)
    w = weights(np.asarray(tk))

    def obj(th):
        eta = off + th[0] * l5
        r = yt * np.exp(-eta)
        return float(np.sum(w * (r - np.log(r) - 1.0))), np.array([np.sum(w * (1.0 - r) * l5)])

    x0 = np.array([min(max(0.0, cap[0]), cap[1])])
    r = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=[cap], options=dict(maxiter=2000, ftol=1e-14, gtol=1e-10))
    return float(r.x[0])


def walk_kappa(fr: dict, yt, close, l5, base=None, pool_lt=None, cap: tuple = (0.0, 1.0)) -> tuple:
    """Годовой проход DN: -> (ln F, снимки по годам). Пул года Y — пары с `close` < 1.1.Y и конечными yt, l5 (NaT < … — False: пара без строки t⁺ + k вне пула); строки года Y — даты d этого года.
    Нет пула — ln HS22. `pool_lt(Y)` — граница пула вместо 1.1.Y и `cap` — границы κ: только для тестов-мутантов."""
    base = fr["b0"] if base is None else base
    out = np.array(base, float, copy=True)
    snaps = []
    for Y in years_of(fr):
        cut = _jan(Y) if pool_lt is None else pool_lt(Y)
        pool = (close < cut) & np.isfinite(yt) & np.isfinite(l5)
        k = np.nan
        if pool.any():
            k = fit_kappa(yt[pool], fr["m22"][pool], l5[pool], fr["tk"][pool], cap)
            rows = _rows(fr, Y) & np.isfinite(l5)
            out[rows] = (fr["m22"] + k * l5)[rows]
        snaps.append(dict(year=Y, n_pool=int(pool.sum()), n_dates=int(len(np.unique(fr["tp"][pool]))), kappa=k))
    return out, pd.DataFrame(snaps)


def dn(fr: dict, l5=None, **kw) -> tuple:
    return walk_kappa(fr, fr["yb"], fr["close"], fr["l5"] if l5 is None else l5, **kw)


def dn0(fr: dict) -> tuple:
    return walk_kappa(fr, fr["y"], fr["tp"], fr["l5"])


def dnp(fr: dict) -> tuple:
    return walk_kappa(fr, fr["yb"], fr["close"], shifted_l5(fr))


def series(fr: dict) -> tuple:
    """-> ({имя: ln F}, {имя: снимки годов}) всех рядов цикла на кадре (B0 = HS22, справочный M22 в реестр не входит)."""
    ser, snaps = {"B0": fr["b0"], "M22": fr["m22"]}, {}
    ser["ASY"] = asy(fr["m22"], fr["l5"])
    ser["ASYL"], ser["ASYp"], ser["ASYs"] = asyl(fr), asyp(fr), asys(fr)
    for nm, f in (("DN", dn), ("DN0", dn0), ("DNp", dnp)):
        ser[nm], snaps[nm] = f(fr)
    ser["C1k"] = c1k(fr)
    return ser, snaps


def chain(fr: dict, name: str, l5) -> np.ndarray:
    """ln F цепочки `name` ∈ {ASY, DN} на подменённом ℓ5 (к2: переставленные блоки; M22 не трогается, κ у DN выбирается заново)."""
    if name == "ASY":
        return asy(fr["m22"], l5)
    if name == "DN":
        return dn(fr, l5)[0]
    raise ValueError(f"цепочка {name!r}: допустимы ASY, DN")
