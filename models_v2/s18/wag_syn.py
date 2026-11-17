"""W12-AG, синтетические миры допуска (карточка `docs/otchety/harj_struct/W12/AG/CARD.md`, разд. 10). Реальные бары M10, календарь, S-RCK (F⁰, π⁰, C_R) и K1; цель — синтетическая.
Статус: DEVELOPMENT. Реальная RV t⁺ не читается: кадр `wag_walk.frame` несёт rv = NaN до подстановки цели мира. Генерация последовательна по построению: g*_d — функция баров ≤ d 18:40 и π⁰_d
(известны при выпуске), шум ε пары независим; будущий Y не входит в состояние, порождающее Y.
- `null(Fr, seed)` — нулевой мир (= `wk_syn.null` над F⁰ = S-RCK): Y = F⁰·exp(ε), ε ~ N(−σ₀²/2, σ₀²), σ₀ = 0,5; E[Y | I_d] = F⁰ (B8).
- `positive(Fr, seed)` — эффект контекстных весов в конечном F: Y = F⁰·exp(g*)·exp(ε), g*_d = π⁰_d·ΔH*_d, ΔH* — ΔH архитектуры при истинных a* = `A_POS`
  (s*_k = c·(f1_{k−1} − 0,3·f1_k), c = 0,8: вес бара растёт после крупного предыдущего бара и падает у собственного всплеска — последовательный и собственный контекст; положение не участвует;
  калибровка до допуска на реальных барах без цели: sd g* 0,081, mean −0,087 на активных датах, выигрыш оракула ≈ 5 % QLIKE). Оракул F* = F⁰·e^{g*} (информация — бары ≤ d, π⁰_d, a*).
- `simple(Fr, seed)` — верна позиционная агрегация (контроль «простая модель»): s*_k = B·(2τ_k − 1)², та же схема (`A_SIMPLE`).
- `stress(Fr, seed)` — нулевой мир с σ₀ = 0,8 (шум тяжелее предположений допуска).
API: `S0`, `S_STRESS`, `A_POS`, `A_SIMPLE`, `truth(Fr, a_true) -> g*`, `null`, `positive`, `simple`, `stress`, `oracle(Fr, a_true)`, `qlike(Y, F)`."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wag_model as WM

S0, S_STRESS = 0.5, 0.8
C_POS, B_SIMPLE = 0.8, 1.0
A_POS = np.zeros(WM.NA)
A_POS[0], A_POS[3] = -0.3 * C_POS, C_POS    # f1 лаг 0 и лаг 1 (столбцы `wag_model.design`)
A_SIMPLE = np.zeros(WM.NA)
A_SIMPLE[10] = B_SIMPLE                     # B·(2τ − 1)² (столбец p2 `wag_model.design`)


def _eps(n: int, seed: int, s0: float) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(n)
    return -0.5 * s0 ** 2 + s0 * xi


def truth(Fr, a_true) -> np.ndarray:
    """g*_d = π⁰_d·ΔH*_d на всех 2198 датах (ΔH* — `wag_model.forward` при a*, контекст — исходный порядок баров)."""
    rows = np.arange(len(Fr["d"]))
    return Fr["pi0"] * WM.predict(np.asarray(a_true, float), WM.Sub(Fr["T"], rows, Fr["T"]["Z"]["main"]))


def null(Fr, seed: int) -> np.ndarray:
    return Fr["F0"] * np.exp(_eps(len(Fr["F0"]), seed, S0))


def stress(Fr, seed: int) -> np.ndarray:
    return Fr["F0"] * np.exp(_eps(len(Fr["F0"]), seed, S_STRESS))


def positive(Fr, seed: int) -> np.ndarray:
    return Fr["F0"] * np.exp(truth(Fr, A_POS) + _eps(len(Fr["F0"]), seed, S0))


def simple(Fr, seed: int) -> np.ndarray:
    return Fr["F0"] * np.exp(truth(Fr, A_SIMPLE) + _eps(len(Fr["F0"]), seed, S0))


def oracle(Fr, a_true) -> np.ndarray:
    return Fr["F0"] * np.exp(truth(Fr, a_true))


def qlike(Y, F) -> float:
    u = np.asarray(Y, float) / np.asarray(F, float)
    return float(np.mean(u - np.log(u) - 1.0))
