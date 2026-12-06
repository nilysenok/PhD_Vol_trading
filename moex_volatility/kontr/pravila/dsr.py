"""K19: Deflated Sharpe Ratio (Bailey, López de Prado, 2014) — формула `PRAVILA_2.md`, дополнение 06.12.2026 15:40, п. 4.

DSR = Φ( (SR − SR₀)·√(T−1) / √(1 − γ₃·SR + (γ₄−1)/4·SR²) ),
SR₀ = √V·((1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))), γ — постоянная Эйлера — Маскерони.
Все величины — в ДНЕВНЫХ единицах (SR — дневной Шарп, V — дисперсия дневных Шарпов), T — число дней, γ₃ — асимметрия, γ₄ — эксцесс
(не избыточный: у нормального ряда 3). N = 1 даёт SR₀ = 0 (DSR = PSR против нуля). Только стандартная библиотека и numpy.
"""
import math
from statistics import NormalDist

import numpy as np

EULER = 0.5772156649015329
_N = NormalDist()
GODOVAYA_SHKALA = 252          # одно определение проекта (`metriki.BPY`): дневной Шарп = годовой / √252


def momenty_ryada(x):
    """(T, среднее, std при ddof = 1, асимметрия, эксцесс не избыточный) ряда; асимметрия и эксцесс — отношения центральных моментов
    m3/m2^1,5 и m4/m2² (m — с делителем T). Нулевой разброс или T < 2 — нан в std/асимметрии/эксцессе."""
    x = np.asarray(x, dtype=float)
    t = int(x.size)
    if t < 2:
        return t, float(np.mean(x)) if t else float("nan"), float("nan"), float("nan"), float("nan")
    m = float(np.mean(x))
    d = x - m
    m2 = float(np.mean(d ** 2))
    sd = float(np.std(x, ddof=1))
    if m2 <= 0:
        return t, m, sd, float("nan"), float("nan")
    return t, m, sd, float(np.mean(d ** 3) / m2 ** 1.5), float(np.mean(d ** 4) / m2 ** 2)


def sr0(dispersiya, n):
    """Ожидаемый наибольший Шарп из n независимых попыток при дисперсии Шарпов `dispersiya` (дневные единицы); n = 1 — 0."""
    if n < 1:
        raise ValueError(f"число попыток n = {n}: нужно n >= 1")
    if n == 1:
        return 0.0
    if dispersiya < 0:
        raise ValueError("дисперсия Шарпов не может быть отрицательной")
    return math.sqrt(dispersiya) * ((1 - EULER) * _N.inv_cdf(1 - 1 / n) + EULER * _N.inv_cdf(1 - 1 / (n * math.e)))


def dsr(sr, t, asimmetriya, ekscess, dispersiya, n):
    """DSR ∈ [0, 1] лучшего варианта: sr — дневной Шарп, t — число дней, asimmetriya/ekscess — γ₃/γ₄ его дневного ряда, dispersiya — V, n — N."""
    return psr(sr, t, asimmetriya, ekscess, sr0(dispersiya, n))


def psr(sr, t, asimmetriya, ekscess, porog=0.0):
    """Вероятность, что истинный дневной Шарп выше `porog` (PSR); при DSR порог — SR₀."""
    if t < 2:
        return float("nan")
    znam = 1 - asimmetriya * sr + (ekscess - 1) / 4 * sr ** 2
    if not znam > 0:
        return float("nan")
    return _N.cdf((sr - porog) * math.sqrt(t - 1) / math.sqrt(znam))


def dispersiya_sharpov(sharpy_dnevnye):
    """V — дисперсия дневных Шарпов по всем попыткам, ddof = 1 (одна попытка или пусто — 0)."""
    x = np.asarray(sharpy_dnevnye, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.var(x, ddof=1)) if x.size > 1 else 0.0


def dnevnoj(sharpe_godovoj):
    """Годовой Шарп проекта → дневной (деление на √252)."""
    return sharpe_godovoj / math.sqrt(GODOVAYA_SHKALA)
