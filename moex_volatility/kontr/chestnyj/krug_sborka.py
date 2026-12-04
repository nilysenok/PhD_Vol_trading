"""K7: сборка позиции года из выбранных комбинаций куба: голосование / один / усреднение; без отбора — вся сетка.

Усреднение: позиция = среднее позиций набора (дробная, [−1, 1], без порога). Голосование — `dvizhok.golos` (sign(Σ) при среднем |позиции| > 0,5).
Позиции — float64 на строках [a, b) года бумаги (`kub.granicy_goda`).
"""
import numpy as np

from . import dvizhok


def sobrat(stack, rezhim):
    """stack (n, строк) -> позиция (строк,): 'golos' | 'odin' (первая строка) | 'usr'."""
    stack = np.asarray(stack, float)
    if rezhim == "golos":
        return dvizhok.golos(stack)
    if rezhim == "odin":
        return stack[0].copy()
    if rezhim == "usr":
        return stack.mean(axis=0)
    raise ValueError(f"сборка {rezhim}")


def pozicii_goda(kub, sid, t, god, ks, rezhim):
    """Позиция года из комбинаций ks (по рангу), float64 на строках года."""
    a, b = kub.granicy_goda(t, god)
    return sobrat(np.asarray(kub.poz(sid, t)[list(ks)][:, a:b], float), rezhim)


def vsya_setka(kub, sid, t, god, rezhim, blok=8192):
    """Усреднение или голосование по ВСЕМ комбинациям сетки (без отбора), блоками по строкам куба."""
    a, b = kub.granicy_goda(t, god)
    P = kub.poz(sid, t)
    K = P.shape[0]
    s, m = np.zeros(b - a, np.int64), np.zeros(b - a, np.int64)
    for k0 in range(0, K, blok):
        x = np.asarray(P[k0:k0 + blok, a:b])
        s += x.sum(axis=0, dtype=np.int64)
        m += np.abs(x).sum(axis=0, dtype=np.int64)
    if rezhim == "usr":
        return s / K
    if rezhim == "golos":
        return np.where(m / K > 0.5, 1.0, 0.0) * np.sign(s)
    raise ValueError(f"сборка {rezhim}")


GODY = (2022, 2023, 2024, 2025)


def pozicii_perioda(kub, sid, t, v, vybory):
    """Позиция бумаги за 2022–2025: годы подряд. vybory: {год: выбор}; v — Variant."""
    return np.concatenate([pozicii_goda(kub, sid, t, g, [k for k, _ in vybory[g]["top10"][:v.top]], v.sborka) for g in GODY])


def pozicii_perioda_vsej_setki(kub, sid, t, rezhim):
    return np.concatenate([vsya_setka(kub, sid, t, g, rezhim) for g in GODY])
