"""W15-HW, синтетика (карточка `docs/otchety/harj_struct/W15/HW/CARD.md` разд. 8). Реальные календарь, W9 (F⁰ := W9), маска и вход φ_d; цели — синтетические.
Статус: DEVELOPMENT. Реальные энергии групп t⁺ не читаются и не используются (кадр `whw_walk.frame(targets=False)`; здесь заменяется только поле `Y`).
Синтетическая сессия — `N` = 64 слота без пропусков: коэффициенты короткой группы (48) и медленной (16) — гауссовы векторы, нормированные на Y_S и Y_L;
бары x = c·Mᵀ (M — матрица ортонормированного Хаара `whw_data.haar`); перестановка контроля W15-HWp — случайная перестановка 64 значений x внутри сессии,
затем то же разложение (`perm_parts`).
- `null(D, seed)` — NULL: Y = W9·e^{σ₀ξ − σ₀²/2}, σ₀ = 0,5 (`wk_syn.null` над F⁰ := W9); доля Y_L/Y ~ Beta(4; 12) независимо от всего; E[Y | x] = W9.
- `eff(D, seed)` — EFF: g_L = +β_L z, g_S = −β_S z (β_L = 0,75, β_S = 0,25), веса w_L = ¼, w_S = ¾; E[Y^k | x] = W9·w_k e^{g_k}/K, K = mean(w_L e^{g_L} + w_S e^{g_S})
  по строкам генератора вне маски; Y^k = E[Y^k | x]·e^{σ_p ξ_k − σ_p²/2}, σ_p = 0,5; Y = Y_L + Y_S. Наклон ln A* в z = 0 равен 0 (w_L β_L = w_S β_S): форма выпукла.
- `prop(D, seed)` — PROP (справочно): E[Y | x] = W9·e^{g}, g = β z − ln mean e^{β z}, β = 0,5; доля Y_L/Y ~ Beta(4; 12) — разбиение без информации.
- `oracle(D, world)` — E[Y | x]: NULL — W9; EFF — W9·A*, A* = (w_L e^{g_L} + w_S e^{g_S})/K; PROP — W9·e^{g}.
z генератора — стандартизация φ по всем строкам вне маски, обрезка [−4; 4], в маске 0 (только генератор).
Seeds разработки (`W15/HW/SEEDS.md`, объявлены до запуска): `PRE_NULL`, `PRE_EFF`, `PRE_PIT`, `PRE_PROP`.
API: `zgen(D)`, `MAT`, `perm_parts(rng, yl, ys)`, `null`, `eff`, `prop`, `oracle`, `WORLDS`, `with_y(D, Y)`, `qlike(y, F)`."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import whw_data as WD
from models_v2.s18 import wk_syn as KS

PRE_NULL, PRE_EFF, PRE_PIT, PRE_PROP = 84400, 84401, 84402, 84403
S0, SP, BETA, AB = 0.5, 0.5, 0.5, (4.0, 12.0)
BL, BS, WL, WS = 0.75, 0.25, 0.25, 0.75


def _mat() -> np.ndarray:
    """M (N × N): строка i — коэффициенты базисного вектора e_i; столбцы — детали уровней 1…6, затем коэффициент среднего; c(x) = x·M, x = c·Mᵀ."""
    ds, a = WD.haar(np.eye(WD.N))
    return np.hstack(ds + [a[:, None]])


MAT = _mat()
NS = sum(WD.N >> j for j in WD.SHORT)           # 32 + 16 = 48 коэффициентов короткой группы (первые столбцы M)


def zgen(D: dict) -> np.ndarray:
    a, ok = D["Z"][:, 0], ~D["mask"]
    mu, sd = a[ok].mean(), a[ok].std(ddof=1)
    return np.where(ok, np.clip((np.nan_to_num(a) - mu) / sd, -4.0, 4.0), 0.0)


def perm_parts(rng, yl: np.ndarray, ys: np.ndarray) -> tuple:
    """Синтетические сессии с энергиями групп (Y_L, Y_S) и перестановка баров: -> (Y_L,π, Y_S,π); Y_L,π + Y_S,π = Y_L + Y_S (до округления)."""
    n = len(yl)
    c = rng.standard_normal((n, WD.N))
    c[:, :NS] *= np.sqrt(ys / (c[:, :NS] ** 2).sum(1))[:, None]
    c[:, NS:] *= np.sqrt(yl / (c[:, NS:] ** 2).sum(1))[:, None]
    x = c @ MAT.T
    xp = np.take_along_axis(x, np.argsort(rng.random((n, WD.N)), axis=1), axis=1)
    cp = xp @ MAT
    return (cp[:, NS:] ** 2).sum(1), (cp[:, :NS] ** 2).sum(1)


def _pack(rng, yl: np.ndarray, ys: np.ndarray, y=None) -> dict:
    ylp, ysp = perm_parts(rng, yl, ys)
    return dict(yl=yl, ys=ys, y=yl + ys if y is None else y, ylp=ylp, ysp=ysp)


def _base(D: dict) -> np.ndarray:
    return np.asarray(D["F0"], float)


def null(D: dict, seed: int) -> dict:
    y = KS.null(dict(F0=_base(D)), seed)
    rng = np.random.default_rng([seed, 1])
    yl = rng.beta(*AB, len(y)) * y
    return _pack(rng, yl, y - yl, y)


def _g_eff(D: dict) -> tuple:
    z, ok = zgen(D), ~D["mask"]
    gl, gs = BL * z, -BS * z
    K = float(np.mean((WL * np.exp(gl) + WS * np.exp(gs))[ok]))
    return gl, gs, K


def eff(D: dict, seed: int) -> dict:
    gl, gs, K = _g_eff(D)
    W = _base(D)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((2, len(W)))
    yl = W * WL * np.exp(gl) / K * np.exp(SP * xi[0] - 0.5 * SP ** 2)
    ys = W * WS * np.exp(gs) / K * np.exp(SP * xi[1] - 0.5 * SP ** 2)
    return _pack(np.random.default_rng([seed, 1]), yl, ys)


def _g_prop(D: dict) -> np.ndarray:
    g, ok = BETA * zgen(D), ~D["mask"]
    return g - float(np.log(np.mean(np.exp(g[ok]))))


def prop(D: dict, seed: int) -> dict:
    W = _base(D)
    rng = np.random.default_rng(seed)
    y = W * np.exp(_g_prop(D) - 0.5 * S0 ** 2 + S0 * rng.standard_normal(len(W)))
    r2 = np.random.default_rng([seed, 1])
    yl = r2.beta(*AB, len(y)) * y
    return _pack(r2, yl, y - yl, y)


def oracle(D: dict, world: str) -> np.ndarray:
    W = _base(D)
    if world == "null":
        return W.copy()
    if world == "eff":
        gl, gs, K = _g_eff(D)
        return W * (WL * np.exp(gl) + WS * np.exp(gs)) / K
    if world == "prop":
        return W * np.exp(_g_prop(D))
    raise SystemExit("мир %r ∉ null, eff, prop" % world)


WORLDS = {"null": null, "eff": eff, "prop": prop}


def with_y(D: dict, Y: dict) -> dict:
    return dict(D, Y={k: np.asarray(v, float) for k, v in Y.items()})


def qlike(y, F) -> float:
    return KS.qlike(y, F)
