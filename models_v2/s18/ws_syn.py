"""W8-S, синтетика допуска (карточка `docs/otchety/harj_struct/W8/S/CARD.md`, разд. 7). Реальные календарь, F⁰ (S-RCK) и состояние склада K; RV_syn = F⁰·exp(ε).
Статус: DEVELOPMENT. Реальная RV t⁺ не читается и не используется (поле `rv` заменяется). z̃ генератора — `wk_syn.zgen` (как у `wp_syn`).
- `g_red(D)` — ln A* мира перераспределения: форма квадратичного мира W5/W6 (`wp_syn.G_Q`: 0,10 z̃₁ + 0,05 z̃₂ + 0,08 z̃₁² − 0,03 z̃₂² + 0,04 z̃₃²) со свободным членом,
  заданным ограничением S: mean e^{g} = 1 по строкам генератора (вне маски). E[U | x] = e^{g}: чистое перераспределение по состояниям, база в среднем откалибрована по QLIKE (E U = 1).
- `redist(D, seed)` — ε = g − σ₀²/2 + σ₀ξ, σ₀ = 0,5 (`wp_syn.S0`). Условный эффект доступен конструкции (тот же класс [1, z̃, z̃²]).
- `bias(D, seed)` — то же с постоянным смещением базы δ = −0,05 (база завышена на ≈ 5 %, знак 2023–2025): E[U | x] = e^{δ + g}. Закреплённый уровень его не исправляет — раскрытие, не условие.
- `oracle(D, delta=0)` — F⁰·e^{δ + g}.
- Seeds разработки (объявлены в `W8/S/SEEDS.md` до запуска): `PRE_NULL`, `PRE_RED`, `PRE_PIT`, `PRE_BIAS`."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wp_syn as S

DELTA = -0.05
PRE_NULL, PRE_RED, PRE_PIT, PRE_BIAS = 61700, 61701, 61702, 61703


def g_red(D: dict) -> np.ndarray:
    g = S.m_of(D, S.G_Q)
    ok = ~D["mask"]
    c = float(g[ok].max())
    return g - (c + float(np.log(np.mean(np.exp(g[ok] - c)))))


def _world(D: dict, seed: int, delta: float) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))
    return D["F0"] * np.exp(delta + g_red(D) - 0.5 * S.S0 ** 2 + S.S0 * xi)


def redist(D: dict, seed: int) -> np.ndarray:
    return _world(D, seed, 0.0)


def bias(D: dict, seed: int) -> np.ndarray:
    return _world(D, seed, DELTA)


def oracle(D: dict, delta: float = 0.0) -> np.ndarray:
    return D["F0"] * np.exp(delta + g_red(D))
