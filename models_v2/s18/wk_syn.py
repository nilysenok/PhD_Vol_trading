"""W3-K, синтетическая цель для проверок до расчёта (карточка `docs/otchety/harj_struct/W3/K/CARD.md`, разд. «Проверки»). Реальные календарь, F⁰ (S-RCK) и состояние x; RV_syn = F⁰·exp(ε).
Статус: DEVELOPMENT. Реальная RV t⁺ не читается и не используется (только поле `rv` заменяется).
- `null(D, seed)` — ε ~ N(−σ₀²/2, σ₀²), σ₀ = 0,5, независимо от x: E[U | x] = 1, F⁰ — истинное среднее (нуль механизма).
- `scale(D, seed)` — сигнал масштаба: ln σ(x) = ln 0,45 + 0,25·z̃₂ + 0,15·z̃₁, медиана постоянна (μ = −0,45²/2), E[U | x] = exp((σ(x)² − 0,45²)/2) — «vol-of-vol» по состоянию дня.
z̃ генератора — стандартизация по всем строкам вне маски, обрезка [−4; 4] (только генератор; в строках маски z̃ := 0 — эти строки не обучаются и не прогнозируются).
API: `zgen(D)`, `null(D, seed)`, `scale(D, seed)`, `with_rv(D, rv)`, `qlike(rv, F)`."""
from __future__ import annotations

import numpy as np

S0, SIG_S, B_S = 0.5, 0.45, (0.15, 0.25)


def zgen(D: dict) -> np.ndarray:
    Z, ok = D["Z"]["main"], ~D["mask"]
    mu, sd = Z[ok].mean(0), Z[ok].std(0, ddof=1)
    return np.where(ok[:, None], np.clip((np.nan_to_num(Z) - mu) / sd, -4.0, 4.0), 0.0)


def null(D: dict, seed: int) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))
    return D["F0"] * np.exp(-0.5 * S0 ** 2 + S0 * xi)


def scale_sigma(D: dict) -> np.ndarray:
    z = zgen(D)
    return SIG_S * np.exp(B_S[0] * z[:, 0] + B_S[1] * z[:, 1])


def scale(D: dict, seed: int) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))
    return D["F0"] * np.exp(-0.5 * SIG_S ** 2 + scale_sigma(D) * xi)


def with_rv(D: dict, rv: np.ndarray) -> dict:
    return dict(D, rv=np.asarray(rv, float))


def qlike(rv, F) -> float:
    u = np.asarray(rv, float) / np.asarray(F, float)
    return float(np.mean(u - np.log(u) - 1.0))
