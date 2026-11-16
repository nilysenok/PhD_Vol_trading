"""W8-T, синтетический мир с эффектом ранга 1 для проверок до расчёта (карточка `docs/otchety/harj_struct/W8/T/CARD.md`, разд. 7). Реальные календарь, F⁰ (S-RCK) и состояние x склада K; RV_syn = F⁰·exp(ε).
Статус: DEVELOPMENT. Реальная RV t⁺ не читается и не используется (поле `rv` заменяется). z̃ генератора — `wk_syn.zgen` (стандартизация по всем строкам вне маски, обрезка ±4; только генератор).
- `r1w(D, seed)` — известная зависимость класса T (эффект, доступный конструкции, с перекрёстными членами): ε = m(x) − σ₀²/2 + σ₀ξ, σ₀ = 0,5, E[U | x] = e^{m},
  m = b'z̃ + c·[(v'w)² − mean((v'w)²)], w_j = z̃_j/√s_j, s_j = sd(z̃_j²) по строкам вне маски; b = (0,10; 0,05; 0), c = 0,10, v = (2, 1, −2)/3
  (M̃ = c·vv': диагональ c·(4, 1, 4)/9, вне диагонали c·(2, −4, −2)/9 — в классе W6-Q2 не представима).
- `oracle_r1(D)` = F⁰·e^{m}; `true_dir(D, T)` — направление ранга 1 в координатах прохода месяца (z̃ и s по T): u ∝ v ⊙ α ⊙ √(s_T/s_ген), α_j = sd_T(z_j)/sd_ген(z_j)
  (аффинная замена z̃_ген = α z̃_T + β переводит (v'w_ген)² в (u'w_T)²·const + линейные члены; обрезка ±4 не учитывается).
- нуль, квадратичный диагональный и линейный миры — `wk_syn.null`, `wp_syn.quadw`, `wp_syn.linw` (импорт без правки).
API: `B_R1`, `C_R1`, `V_R1`, `S0`, `m_r1(D)`, `r1w(D, seed)`, `oracle_r1(D)`, `true_dir(D, T)`."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wk_syn as KS

S0 = 0.5
B_R1 = np.array([0.10, 0.05, 0.0])
C_R1 = 0.10
V_R1 = np.array([2.0, 1.0, -2.0]) / 3.0


def _sgen(D: dict) -> tuple:
    z, ok = KS.zgen(D), ~D["mask"]
    s = (z[ok] ** 2).std(axis=0, ddof=1)
    return z, ok, s


def m_r1(D: dict) -> np.ndarray:
    z, ok, s = _sgen(D)
    q = ((z / np.sqrt(s)) @ V_R1) ** 2
    return z @ B_R1 + C_R1 * (q - q[ok].mean())


def r1w(D: dict, seed: int) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))
    return D["F0"] * np.exp(m_r1(D) - 0.5 * S0 ** 2 + S0 * xi)


def oracle_r1(D: dict) -> np.ndarray:
    return D["F0"] * np.exp(m_r1(D))


def true_dir(D: dict, T: np.ndarray) -> np.ndarray:
    """Направление ранга 1 в координатах w прохода с обучающим множеством T (основное состояние)."""
    Z, ok = D["Z"]["main"], ~D["mask"]
    _, _, sg = _sgen(D)
    sd_all, sd_T = Z[ok].std(0, ddof=1), Z[T].std(0, ddof=1)
    zT = (Z[T] - Z[T].mean(0)) / sd_T
    sT = (np.clip(zT, -4.0, 4.0) ** 2).std(0, ddof=1)
    u = V_R1 * (sd_T / sd_all) * np.sqrt(sT / sg)
    u = u / np.linalg.norm(u)
    return u if u[np.argmax(np.abs(u))] > 0 else -u
