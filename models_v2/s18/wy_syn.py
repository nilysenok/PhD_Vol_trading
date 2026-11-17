"""W10-Y, синтетика допуска (карточка `docs/otchety/harj_struct/W10/Y/CARD.md`, разд. 7). Реальные календарь, F⁰ (в проходе Y — F_A) и состояние склада K; RV_syn = F⁰·exp(ε).
Статус: DEVELOPMENT. Реальная RV t⁺ не читается и не используется (поле `rv` заменяется). z̃ генератора — `wk_syn.zgen` (все строки вне маски, ±4; только генератор).
Нулевой мир — `wk_syn.null`; мир П1 «верна квадратичная форма» — `ws_syn.redist` (импорт без правки). Здесь — два мира с тем же устройством, что `ws_syn.redist`
(ε = g − σ₀²/2 + σ₀ξ, σ₀ = 0,5; свободный член g задан mean e^{g} = 1 по строкам вне маски — условный эффект нулевого среднего множителя):
- `g_form(D)` — П2 «доступный эффект формы: излом в центре, линейные хвосты с разными наклонами, насыщение» (версия 2, 17.11 12:23; ↺ CARD разд. 11):
  Σ_j [a_j z̃_j + c_j |z̃_j|], (a, c) = (0,10; −0,10) — наклон 0,20 слева и насыщение справа; (0; 0,08) — симметричный излом; (0,05; 0,05) — односторонний излом вверх.
  Изломы — в нуле стандартизации генератора (по всем строкам), не в узлах Y1 (квантили T): мир не повторяет базис.
- `g_lin(D)` — линейный (справочно): 0,10 z̃₁ + 0,05 z̃₂ − c.
API: `G_FORM`, `G_LIN`, `g_form`, `g_lin`, `formw(D, seed)`, `linw(D, seed)`, `oracle(D, g)` = F⁰·e^{g}."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wp_syn as S

G_FORM = ((0.10, -0.10), (0.0, 0.08), (0.05, 0.05))
G_LIN = (0.10, 0.05, 0.0)


def _norm(D: dict, g: np.ndarray) -> np.ndarray:
    ok = ~D["mask"]
    c = float(g[ok].max())
    return g - (c + float(np.log(np.mean(np.exp(g[ok] - c)))))


def g_form(D: dict) -> np.ndarray:
    z = KS.zgen(D)
    return _norm(D, sum(a * z[:, j] + c * np.abs(z[:, j]) for j, (a, c) in enumerate(G_FORM)))


def g_lin(D: dict) -> np.ndarray:
    return _norm(D, KS.zgen(D) @ np.asarray(G_LIN, float))


def _world(D: dict, g: np.ndarray, seed: int) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))
    return D["F0"] * np.exp(g - 0.5 * S.S0 ** 2 + S.S0 * xi)


def formw(D: dict, seed: int) -> np.ndarray:
    return _world(D, g_form(D), seed)


def linw(D: dict, seed: int) -> np.ndarray:
    return _world(D, g_lin(D), seed)


def oracle(D: dict, g: np.ndarray) -> np.ndarray:
    return D["F0"] * np.exp(g)
