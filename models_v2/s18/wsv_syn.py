"""W15-SV, синтетика (карточка `docs/otchety/harj_struct/W15/SV/CARD.md` разд. 8). Реальные календарь, W9 (F⁰ := W9), маска и входы x_d; цели — синтетические.
Статус: DEVELOPMENT. Реальные Y, Y⁺, Y⁻ не читаются и не используются (кадр `wsv_walk.frame(targets=False)`; здесь заменяется только поле `Y`).
Синтетические «бары» сессии: n = `NBAR`, n⁺ ~ Bin(n; ½) с обрезкой [1; n − 1]; модули — Y⁺·Dir(1) по n⁺ барам и Y⁻·Dir(1) по n⁻; перестановка контроля W15-SV1p —
случайная перестановка меток знака внутри сессии (`perm_parts`).
- `null(D, seed)` — NULL: Y = W9·e^{σ₀ξ − σ₀²/2}, σ₀ = 0,5 (`wk_syn.null` над F⁰ := W9); доля Y⁺/Y ~ Beta(8; 8) независимо от всего; E[Y | x] = W9.
- `eff(D, seed)` — EFF: g± = ±β z_a, β = 0,5; E[Y^k | x] = W9·e^{g_k}/(2K), K = mean ½(e^{g₊} + e^{g₋}) по строкам генератора вне маски;
  Y^k = E[Y^k | x]·e^{σ_p ξ_k − σ_p²/2}, σ_p = 0,5; Y = Y⁺ + Y⁻. Эффект виден только в раздельных целях (E[Y | x] ∝ cosh(β z_a) не лог-линейна).
- `prop(D, seed)` — PROP (справочно): E[Y | x] = W9·e^{g}, g = β z_a − ln mean e^{β z_a}; доля Y⁺/Y ~ Beta(8; 8) — разбиение без информации.
- `oracle(D, world)` — E[Y | x]: NULL — W9; EFF — W9·A*, A* = ½(e^{g₊} + e^{g₋})/K; PROP — W9·e^{g}.
z_a генератора — стандартизация a по всем строкам вне маски, обрезка [−4; 4], в маске 0 (только генератор).
Seeds разработки (`W15/SV/SEEDS.md`, объявлены до запуска): `PRE_NULL`, `PRE_EFF`, `PRE_PIT`, `PRE_PROP`.
API: `zgen(D)`, `perm_parts(rng, yp, ym)`, `null`, `eff`, `prop`, `oracle`, `with_y(D, Y)`, `qlike(y, F)`."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wk_syn as KS

PRE_NULL, PRE_EFF, PRE_PIT, PRE_PROP = 84300, 84301, 84302, 84303
S0, SP, BETA, AB, NBAR = 0.5, 0.5, 0.5, (8.0, 8.0), 53


def zgen(D: dict) -> np.ndarray:
    a, ok = D["Z"][:, 0], ~D["mask"]
    mu, sd = a[ok].mean(), a[ok].std(ddof=1)
    return np.where(ok, np.clip((np.nan_to_num(a) - mu) / sd, -4.0, 4.0), 0.0)


def perm_parts(rng, yp: np.ndarray, ym: np.ndarray) -> tuple:
    """Синтетические бары сессии и перестановка меток знака: -> (Y⁺_π, Y⁻_π); Y⁺_π + Y⁻_π = Y⁺ + Y⁻ (до округления), числа знаков сохранены."""
    n = len(yp)
    npos = np.clip(rng.binomial(NBAR, 0.5, n), 1, NBAR - 1)
    pos = np.arange(NBAR)[None, :] < npos[:, None]
    G = rng.exponential(size=(n, NBAR))
    sp, sm = np.where(pos, G, 0.0).sum(1), np.where(pos, 0.0, G).sum(1)
    q = np.where(pos, G * (yp / sp)[:, None], G * (ym / sm)[:, None])
    pp = np.take_along_axis(pos, np.argsort(rng.random((n, NBAR)), axis=1), axis=1)
    return np.where(pp, q, 0.0).sum(1), np.where(pp, 0.0, q).sum(1)


def _pack(rng, yp: np.ndarray, ym: np.ndarray, y=None) -> dict:
    ypp, ymp = perm_parts(rng, yp, ym)
    return dict(yp=yp, ym=ym, y=yp + ym if y is None else y, ypp=ypp, ymp=ymp)


def _base(D: dict) -> np.ndarray:
    return np.asarray(D["F0"], float)


def null(D: dict, seed: int) -> dict:
    y = KS.null(dict(F0=_base(D)), seed)
    rng = np.random.default_rng([seed, 1])
    yp = rng.beta(*AB, len(y)) * y
    return _pack(rng, yp, y - yp, y)


def _g_eff(D: dict) -> tuple:
    z, ok = zgen(D), ~D["mask"]
    gp, gm = BETA * z, -BETA * z
    K = float(np.mean(0.5 * (np.exp(gp) + np.exp(gm))[ok]))
    return gp, gm, K


def eff(D: dict, seed: int) -> dict:
    gp, gm, K = _g_eff(D)
    W = _base(D)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((2, len(W)))
    yp = W * np.exp(gp) / (2 * K) * np.exp(SP * xi[0] - 0.5 * SP ** 2)
    ym = W * np.exp(gm) / (2 * K) * np.exp(SP * xi[1] - 0.5 * SP ** 2)
    return _pack(np.random.default_rng([seed, 1]), yp, ym)


def _g_prop(D: dict) -> np.ndarray:
    g, ok = BETA * zgen(D), ~D["mask"]
    return g - float(np.log(np.mean(np.exp(g[ok]))))


def prop(D: dict, seed: int) -> dict:
    W = _base(D)
    rng = np.random.default_rng(seed)
    y = W * np.exp(_g_prop(D) - 0.5 * S0 ** 2 + S0 * rng.standard_normal(len(W)))
    r2 = np.random.default_rng([seed, 1])
    yp = r2.beta(*AB, len(y)) * y
    return _pack(r2, yp, y - yp, y)


def oracle(D: dict, world: str) -> np.ndarray:
    W = _base(D)
    if world == "null":
        return W.copy()
    if world == "eff":
        gp, gm, K = _g_eff(D)
        return W * 0.5 * (np.exp(gp) + np.exp(gm)) / K
    if world == "prop":
        return W * np.exp(_g_prop(D))
    raise SystemExit("мир %r ∉ null, eff, prop" % world)


WORLDS = {"null": null, "eff": eff, "prop": prop}


def with_y(D: dict, Y: dict) -> dict:
    return dict(D, Y={k: np.asarray(v, float) for k, v in Y.items()})


def qlike(y, F) -> float:
    return KS.qlike(y, F)
