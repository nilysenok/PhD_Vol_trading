"""K7: поправка на число попыток для лучшего варианта (PRAVILA, «Что этот поиск означает», п. 2): DSR с фактическим N и бутстрап-интервал Шарпа.

Шарп — как в таблице: mean(excess)·√252 / std(total, ddof=1). DSR — Bailey & López de Prado: порог SR0 = √V·((1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(N·e))), V — дисперсия
дневных Шарпов всех N попыток той же стратегии; DSR = Φ((SR − SR0)·√(T−1) / √(1 − γ3·SR + (γ4−1)/4·SR²)), SR — дневной Шарп (γ4 — эксцесс без вычитания 3).
Интервал — скользящие блоки по 21 дню, 5000 повторов, зерно 20261204; границы 2,5 % и 97,5 %.
"""
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

BPY = 252
EULER = 0.5772156649015329
BLOK, N_BOOT, ZERNO = 21, 5000, 20261204


def sharpe(excess, total):
    return float(np.mean(excess) * np.sqrt(BPY) / np.std(total, ddof=1))


def dsr(excess, total, sharpe_popytok_god, n):
    """(DSR, порог SR0 в годовых единицах, T). sharpe_popytok_god — годовые Шарпы всех n попыток той же стратегии."""
    T = len(excess)
    sr = sharpe(excess, total) / np.sqrt(BPY)
    v = float(np.var(np.asarray(sharpe_popytok_god, float) / np.sqrt(BPY), ddof=1))
    sr0 = np.sqrt(v) * ((1 - EULER) * norm.ppf(1 - 1 / n) + EULER * norm.ppf(1 - 1 / (n * np.e)))
    g3, g4 = float(skew(excess)), float(kurtosis(excess, fisher=False))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr)
    return float(norm.cdf(z)), float(sr0 * np.sqrt(BPY)), T


def interval(excess, total, zerno=ZERNO):
    """Бутстрап Шарпа блоками: (нижняя, верхняя граница 95 %)."""
    excess, total = np.asarray(excess, float), np.asarray(total, float)
    T = len(excess)
    rng = np.random.default_rng(zerno)
    nb = -(-T // BLOK)
    start = rng.integers(0, T - BLOK + 1, (N_BOOT, nb))
    idx = (start[:, :, None] + np.arange(BLOK)).reshape(N_BOOT, -1)[:, :T]
    e, t = excess[idx], total[idx]
    sh = e.mean(axis=1) * np.sqrt(BPY) / t.std(axis=1, ddof=1)
    return float(np.quantile(sh, 0.025)), float(np.quantile(sh, 0.975))


def stroka(port, sharpe_popytok_god, n):
    ex, tot = port["excess_ret"].values, port["total_ret"].values
    d, sr0, T = dsr(ex, tot, sharpe_popytok_god, n)
    lo, hi = interval(ex, tot)
    return {"sharpe": sharpe(ex, tot), "ci95_nizh": lo, "ci95_verh": hi, "N_popytok": n, "porog_SR0_god": sr0, "DSR": d, "T_dnej": T}


def tablica(porty, sharpe_popytok, n):
    """porty: {(variant, strategiya): ряды портфеля при основном исполнении}; sharpe_popytok: {strategiya: [N годовых Шарпов]}."""
    rows = []
    for (var, sid), port in porty.items():
        rows.append({"variant": var, "strategiya": sid, "ispolnenie": "zakrytie_d", **stroka(port, sharpe_popytok[sid], n)})
    return pd.DataFrame(rows)
