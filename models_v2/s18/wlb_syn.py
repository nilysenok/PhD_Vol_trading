"""W15-LB, синтетика допуска (карточка `docs/otchety/harj_struct/W15/LB/CARD.md`, разд. 10; seeds — `W15/LB/SEEDS.md`). Кадр `wlb_walk.syn_frame` с F⁰ = W9, поле rv заменяется.
Статус: DEVELOPMENT. Реальная RV t⁺ не читается и не используется. z̃ генератора — `wk_syn.zgen` (по всем строкам вне маски, только генератор).
- `null` — `wk_syn.null` над W9: ε ~ N(−σ₀²/2, σ₀²), σ₀ = 0,5, E[RV | ·] = W9.
- `eff` — мир хвоста (условный J): ρ = clip(z̃₂, ±`RCLIP`); j*(z) = `JMID` + `AMP`·ρ; p(z) — корень j(p) = −κp + ln(1 − p + p·e^{κ}) = j* на [0; p_max], p_max = argmax j;
  ε = c₀ + σ_g ξ + κ(B − p), B ~ Bernoulli(p), κ = −2 (скачки ошибки вниз, Y ≈ W9·e^{−2}, p ∈ [0,018; 0,47]); c₀ = −σ_g²/2 − ln mean_ok e^{j*}. E[ε | z] = c₀ (центр постоянен),
  ln E[e^{ε − c₀} | z] = σ_g²/2 + j*(z); логнормальная оценка дала бы (σ_g² + κ²p(1 − p))/2 — выше истинной; в маске p = 0.
- `oracle(D)` — W9·E[Y/W9 | z] = W9·exp(j* − ln mean_ok e^{j*}) (в маске — W9); `g_eff(D)` = ln(oracle/W9).
- `lnorm` — `wk_syn.scale` над W9 (условный масштаб, логнормальный; только диагностика); `lnorm_oracle` — W9·exp((σ(z)² − 0,45²)/2).
Seeds разработки: `PRE_NULL`, `PRE_EFF`, `PRE_PIT`, `PRE_LN`."""
from __future__ import annotations

import sys

import numpy as np

from models_v2.s18 import wk_syn as KS

S0, SG, KAPPA, JMID, AMP, RCLIP = KS.S0, 0.5, -2.0, 0.22, 0.10, 2.0
PRE_NULL, PRE_EFF, PRE_PIT, PRE_LN = 84600, 84601, 84602, 84603


def jump(p: np.ndarray, k: float | None = None) -> np.ndarray:
    """j(p) = ln E[e^{κ(B − p)}] = −κp + ln(1 − p + p·e^{κ}); κ по умолчанию — `KAPPA` в момент вызова (не при определении, № 204 в)."""
    k = KAPPA if k is None else k
    p = np.asarray(p, float)
    return -k * p + np.log1p(p * np.expm1(k))


def p_max(k: float | None = None) -> float:
    """argmax j: 1 + p(e^κ − 1) = (e^κ − 1)/κ."""
    k = KAPPA if k is None else k
    return float((np.expm1(k) / k - 1.0) / np.expm1(k))


def p_of(js: np.ndarray, k: float | None = None) -> np.ndarray:
    """Корень j(p) = js на [0; p_max] (j возрастает), бисекция 200 шагов; js вне [0; j(p_max)] — отказ."""
    k = KAPPA if k is None else k
    js = np.asarray(js, float)
    hi0 = p_max(k)
    if (js < 0).any() or (js > float(jump(hi0, k))).any():
        raise SystemExit("wlb_syn: цель j* вне [0; j(p_max)] — отказ")
    lo, hi = np.zeros_like(js), np.full_like(js, hi0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        up = jump(mid, k) < js
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return 0.5 * (lo + hi)


def jstar(D: dict) -> np.ndarray:
    ok = ~D["mask"]
    rho = np.clip(KS.zgen(D)[:, 1], -RCLIP, RCLIP)
    return np.where(ok, JMID + AMP * rho, 0.0)


def g_eff(D: dict) -> np.ndarray:
    ok, j = ~D["mask"], jstar(D)
    c = float(j[ok].max())
    lm = c + float(np.log(np.mean(np.exp(j[ok] - c))))
    return np.where(ok, j - lm, 0.0)


def null(D: dict, seed: int) -> np.ndarray:
    return KS.null(D, seed)


def eff(D: dict, seed: int, k: float | None = None) -> np.ndarray:
    """k — знак и размер скачка (по умолчанию `KAPPA` = −2; k = +2 — скачки вверх, только диагностика `wlb_chk --tail`)."""
    k = KAPPA if k is None else k
    ok, j = ~D["mask"], jstar(D)
    p = np.where(ok, p_of(j, k), 0.0)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(len(p))
    B = (rng.random(len(p)) < p).astype(float)
    c0 = -0.5 * SG ** 2 - float(np.log(np.mean(np.exp(j[ok]))))
    eps = np.where(ok, c0 + SG * xi + k * (B - p), -0.5 * SG ** 2 + SG * xi)
    return D["F0"] * np.exp(eps)


def oracle(D: dict) -> np.ndarray:
    return D["F0"] * np.exp(g_eff(D))


def lnorm(D: dict, seed: int) -> np.ndarray:
    return KS.scale(D, seed)


def lnorm_oracle(D: dict) -> np.ndarray:
    return D["F0"] * np.exp(0.5 * (KS.scale_sigma(D) ** 2 - KS.SIG_S ** 2))


if __name__ == "__main__":       # модуль без CLI: запуск — отказ с rc 2, а не молчаливый rc 0 (№ 187)
    print(__doc__)
    sys.exit(2)
