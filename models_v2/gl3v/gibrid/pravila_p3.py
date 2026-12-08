"""Правила Э+ (Z08, карточка К08): P3 — веса w ≥ 0 без условия Σw = 1; P2с — свои веса по бумагам, стянутые к общим с долей 0,5.

Оба — по пулу `pravila_p.Pul` (исправленные Д ряды): расширяющееся окно, уровни, пересчёт в первый торговый день месяца, на дату пересмотра j0 только строки с `tp` ≤ d
(`smes.chislo_izvestnyh` через `Ryad.k`), до `MIN_ISTORIYA` известных дат — P1 (как у P2).
- P3: общие для бумаг w ≥ 0, минимум Σ om·(rv/f + ln f), f = X·w; сумма весов не фиксирована (уровень входит в веса); om — вес строки 1/(P·n бумаги).
- P2с: свои веса бумаги (w ≥ 0, Σw = 1, QLIKE по известным строкам бумаги) × 0,5 + общие веса P2 (расширяющееся, уровни) × 0,5; нет известных строк бумаги — общие.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from . import pravila_p as PP
from .smes import MIN_ISTORIYA

DOLYA_P2S = 0.5
IMENA = ("P3", "P2s")


def minimum_p3(X, rv, om) -> np.ndarray:
    """w ≥ 0 с минимумом Σ om·(rv/f + ln f), f = X·w, без условия Σw = 1. Старты: равные веса и веса P2, у обоих уровень — QLIKE-оптимальный множитель (Σ om·rv/f)."""
    X, rv, om = np.asarray(X, float), np.asarray(rv, float), np.asarray(om, float)
    K = X.shape[1]
    s = float(np.dot(om, rv))
    r, Xs = rv / s, X / s  # масштаб: потеря меняется на константу, минимизатор по w — нет

    def fg(w):
        z = np.maximum(np.einsum("ij,j->i", Xs, w), 1e-300)
        q = r / z
        return float(np.dot(om, q + np.log(z))), np.einsum("ij,i->j", Xs, om * (1.0 - q) / z)

    def s_urovnem(u):
        return u * float(np.dot(om, r / np.einsum("ij,j->i", Xs, u)))  # f = c·(X·u): минимум по c — c = Σ om·r/(X·u)

    best, bv = None, np.inf
    for u in (np.full(K, 1.0 / K), PP.minimum_simpleksa_k(X, rv, om, False)):
        w0 = s_urovnem(u)
        res = minimize(fg, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * K, options=dict(maxiter=2000, ftol=1e-15, gtol=1e-12))
        for w in (w0, np.clip(res.x, 0.0, None)):
            v = fg(w)[0] if w.sum() > 0 else np.inf
            if v < bv:
                best, bv = w, v
    return best


def vesa_p3(pul: PP.Pul) -> dict:
    """Веса P3 по первым дням месяцев: j0 → (K,); до MIN_ISTORIYA известных дат — равные (прогноз при этом — P1)."""
    out = {}
    for j0 in (int(x) for x in pul.nach):
        if pul.R.nk[j0] < MIN_ISTORIYA:
            out[j0] = pul.ravnye()
            continue
        idx, om = pul.stroki(j0, None)
        out[j0] = minimum_p3(pul.X[idx], pul.rv[idx], om) if len(idx) else pul.ravnye()
    return out


def prognoz_p3(pul: PP.Pul, vesa: dict) -> np.ndarray:
    """Прогноз P3 на строках пула: веса месяца строки; суммы весов не нормируются."""
    return pul.prognoz(vesa, False)


def vesa_p2s(pul: PP.Pul, dolya: float = DOLYA_P2S) -> dict:
    """Свои веса по бумагам, стянутые к общим: j0 → (nt, K). Общие — `Pul.ves_p2(j0, None, False)`; до MIN_ISTORIYA — равные."""
    R, out = pul.R, {}
    for j0 in (int(x) for x in pul.nach):
        wc = pul.ravnye() if R.nk[j0] < MIN_ISTORIYA else pul.ves_p2(j0, None, False)
        ws = np.tile(wc, (R.nt, 1))
        if R.nk[j0] >= MIN_ISTORIYA:
            for i, (a, _) in enumerate(R.sl):
                p = np.arange(a, a + int(R.k[j0, i]))
                if len(p):
                    wi = PP.minimum_simpleksa_k(pul.X[p], pul.rv[p], np.full(len(p), 1.0 / len(p)), False)
                    ws[i] = dolya * wi + (1.0 - dolya) * wc
        out[j0] = ws
    return out


def prognoz_p2s(pul: PP.Pul, vesa: dict) -> np.ndarray:
    """Прогноз P2с: строка берёт веса своей бумаги в месяце своей даты; месяц, начатый до MIN_ISTORIYA известных дат, — P1."""
    R = pul.R
    j0r = R.m0[R.dj]
    W = np.stack([vesa[int(j)][t] for j, t in zip(j0r, R.ti)])
    f = np.einsum("ij,ij->i", W, pul.X)
    return np.where(R.nk[j0r] < MIN_ISTORIYA, np.exp(pul.LX.mean(axis=1)), f)
