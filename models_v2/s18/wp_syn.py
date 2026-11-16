"""W5-P, синтетическая цель для проверок до расчёта (карточка `docs/otchety/harj_struct/W5/P/CARD.md`, разд. 9). Реальные календарь, F⁰ (S-RCK) и состояние x склада K; RV_syn = F⁰·exp(ε).
Статус: DEVELOPMENT. Реальная RV t⁺ не читается и не используется (поле `rv` заменяется). z̃ генератора — `wk_syn.zgen` (стандартизация по всем строкам вне маски, обрезка ±4; только генератор).
- `quadw(D, seed)` — известная квадратичная зависимость в классе P1/P2: ε = m(x) − σ₀²/2 + σ₀ξ, σ₀ = 0,5, m = Xq·G, Xq = [1, z̃, z̃²]; E[U | x] = e^{m}.
  G = (−0,09; 0,10; 0,05; 0; 0,08; −0,03; 0,04): ln E[U|x] = 0,10 z̃₁ + 0,05 z̃₂ + 0,08 (z̃₁² − 1) − 0,03 (z̃₂² − 1) + 0,04 (z̃₃² − 1).
- `linw(D, seed)` — без квадратичной зависимости: m = 0,10 z̃₁ + 0,05 z̃₂ (квадратичные коэффициенты 0).
- нуль и сигнал масштаба K — `wk_syn.null`, `wk_syn.scale` (импорт без правки).
API: `G_Q`, `G_L`, `S0`, `xq(D)`, `m_of(D, G)`, `quadw`, `linw`, `oracle(D, G)`."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wp_model as PM

S0 = 0.5
G_Q = np.array([-0.09, 0.10, 0.05, 0.0, 0.08, -0.03, 0.04])
G_L = np.array([0.0, 0.10, 0.05, 0.0, 0.0, 0.0, 0.0])


def xq(D: dict) -> np.ndarray:
    z = KS.zgen(D)
    return PM.quad(np.hstack([np.ones((len(z), 1)), z]))


def m_of(D: dict, G: np.ndarray) -> np.ndarray:
    return xq(D) @ G


def _world(D: dict, G: np.ndarray, seed: int) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))
    return D["F0"] * np.exp(m_of(D, G) - 0.5 * S0 ** 2 + S0 * xi)


def quadw(D: dict, seed: int) -> np.ndarray:
    return _world(D, G_Q, seed)


def linw(D: dict, seed: int) -> np.ndarray:
    return _world(D, G_L, seed)


def oracle(D: dict, G: np.ndarray) -> np.ndarray:
    return D["F0"] * np.exp(m_of(D, G))
