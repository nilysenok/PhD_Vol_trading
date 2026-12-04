"""K9: сборка позиции года для видов круга 3 (в том числе наборов из десятков тысяч комбинаций) блоками по строкам куба.

Для набора ks с весами w: s = Σ w_k·p_k, m = Σ w_k·|p_k| на строках года. 'golos' (w = 1): sign(s) при m/n > 0,5, иначе 0 (как `dvizhok.golos`);
'usr' (w = 1): s/n; 'ves' (w = max(оценка, 0)): s/Σw; пустой набор или Σw = 0 — позиция 0. Для X03–X05 и X11 действует прежняя сборка.
"""
import numpy as np

from . import dvizhok, krug_schet
from .krug3_vybor import POISKI_KRUGA_3

GODY = krug_schet.GODY


def pozicija_goda(kub, sid, t, god, r, sborka, blok=2048):
    """Позиция года (float64, строки года бумаги) из выбора r (`ks`, `ocenki`) по сборке 'golos' | 'usr' | 'ves'."""
    a, b = kub.granicy_goda(t, god)
    ks = np.asarray(r["ks"], int)
    n = len(ks)
    w = np.maximum(np.asarray(r["ocenki"], float), 0.0) if sborka == "ves" else np.ones(n)
    if n == 0 or w.sum() <= 0:
        return np.zeros(b - a)
    P = kub.poz(sid, t)
    s, m = np.zeros(b - a), np.zeros(b - a)
    for i in range(0, n, blok):
        x = np.asarray(P[ks[i:i + blok], a:b], float) * w[i:i + blok, None]      # без BLAS: matmul на macOS (Accelerate) даёт ложные предупреждения
        s += x.sum(axis=0)
        m += np.abs(x).sum(axis=0)
    if sborka == "golos":
        return np.where(m / n > 0.5, 1.0, 0.0) * np.sign(s)
    if sborka in ("usr", "ves"):
        return s / w.sum()
    raise ValueError(f"сборка {sborka}")


def pozicii_varianta(kub, v, vybory):
    """{sid: {t: позиции 2022–2025}} варианта v по выборам {(sid, t, год): выбор}; виды круга 3 — своя сборка, остальные — прежняя."""
    if v.poisk not in POISKI_KRUGA_3:
        return krug_schet.pozicii_varianta(kub, v, vybory)
    return {sid: {t: np.concatenate([pozicija_goda(kub, sid, t, g, vybory[(sid, t, g)], v.sborka) for g in GODY]) for t in kub.bumagi()} for sid in dvizhok.STRATEGII}
