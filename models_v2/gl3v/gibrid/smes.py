"""Движок весов смеси шагом вперёд (Z03, карточка К01): на дату d в оценку входят только строки с датой цели `tp` ≤ d.

`Ryad` держит строки панели (ticker, date, tp, rv, f_harj, f_lgbm, f_xgb), считает для каждой бумаги и даты число известных строк
(`chislo_izvestnyh` — единственное место, где решается «известно»), веса правил A1–A4 и прогнозы смесей.
Потеря — QLIKE (`metr.qlike`); средняя потеря — среднее по бумагам среднего по бумаге (М17, Д7), а не по строкам.
Смесь в уровнях: f = Σ w_j f_j; в логарифмах: f = exp(Σ w_j ln f_j). До `MIN_ISTORIYA` известных дат любое правило A3/A4 = A2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metr

KOMP = ("harj", "lgbm", "xgb")
MIN_ISTORIYA = 126  # известных дат до первого правила A3/A4 (карточка К01)
OKNA_A3 = (63, 126, 252, 504)
OKNA_A4 = (252, 504, None)  # None — расширяющееся окно
DOLYA_STYAG = 0.5  # свои веса A4 = 0.5·свои + 0.5·общие
SHAG_MIN = 0.003  # точность поиска весов A4 (шаг сетки весов)


@dataclass(frozen=True)
class Pravilo:
    imya: str
    tip: str  # A1 | A2 | A3 | A4
    W: int | None = None
    svoi: bool = False
    log: bool = False


def chislo_izvestnyh(tp, d):
    """Сколько строк (tp отсортирован) известно на дату d: цель наступила, tp ≤ d. Единственное место решения «известно»."""
    return np.searchsorted(tp, d, side="right")


def po_bumagam(sredn, chislo):
    """М17-свёртка: среднее по бумагам их средних (бумаги без строк не входят); sredn (…, nt, m), chislo (…, nt)."""
    ok = chislo > 0
    s = np.where(ok[..., None], sredn, 0.0).sum(axis=-2)
    n = ok.sum(axis=-1)[..., None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan)


def _setka(shag: float) -> np.ndarray:
    n = int(round(1 / shag))
    return np.array([(a / n, b / n, (n - a - b) / n) for a in range(n + 1) for b in range(n + 1 - a)])


GRID = _setka(0.1)


def _cel(X, rv, om, log, C):
    """Взвешенная средняя потеря смесей C (m,3) без слагаемых, не зависящих от весов (rv/f + ln f; в логарифмах z = ln f)."""
    Z = np.einsum("ij,kj->ik", X, C)  # не matmul: на macOS BLAS даёт ложные предупреждения
    v = rv[:, None] * np.exp(-Z) + Z if log else rv[:, None] / Z + np.log(Z)
    return np.einsum("i,ik->k", om, v)


def _sosedi(w, s):
    out = []
    for i in range(3):
        for j in range(3):
            t = min(s, w[j])
            if i != j and t > 0:
                c = w.copy()
                c[i] += t
                c[j] -= t
                out.append(c)
    return np.array(out)


def minimum_simpleksa(X, rv, om, log, shag_min=SHAG_MIN):
    """Веса w ≥ 0, Σw = 1, дающие минимум средней потери смеси: сетка 0.1, затем шаги пополам до `shag_min` (X — f или ln f)."""
    obj = _cel(X, rv, om, log, GRID)
    w, best = GRID[int(np.argmin(obj))], float(obj.min())
    s = 0.05
    while s >= shag_min:
        for _ in range(500):
            C = _sosedi(w, s)
            o = _cel(X, rv, om, log, C)
            if o.min() < best:
                w, best = C[int(np.argmin(o))], float(o.min())
            else:
                break
        s /= 2
    return w


class Ryad:
    def __init__(self, df: pd.DataFrame):
        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
        self.df = df
        self.tickers = sorted(df["ticker"].unique())
        self.nt = len(self.tickers)
        self.ti = pd.Categorical(df["ticker"], categories=self.tickers).codes.astype(int)
        self.D = np.sort(df["date"].unique())
        self.T = len(self.D)
        self.dj = np.searchsorted(self.D, df["date"].to_numpy())
        self.rv = df["rv"].to_numpy(float)
        self.tp = df["tp"].to_numpy("datetime64[ns]")
        self.F = df[[f"f_{c}" for c in KOMP]].to_numpy(float)
        self.LF = np.log(self.F)
        self.L = metr.qlike(self.F, self.rv[:, None])
        self.sl = [(int(np.searchsorted(self.ti, i, "left")), int(np.searchsorted(self.ti, i, "right"))) for i in range(self.nt)]
        self.k = np.stack([chislo_izvestnyh(self.tp[a:b], self.D) for a, b in self.sl], axis=1)
        tmin = df.groupby("date")["tp"].min().to_numpy("datetime64[ns]")
        self.nk = chislo_izvestnyh(np.sort(tmin), self.D)
        ym = pd.DatetimeIndex(self.D).year * 100 + pd.DatetimeIndex(self.D).month
        self.m0 = pd.Series(np.arange(self.T)).groupby(np.asarray(ym)).transform("min").to_numpy()
        self.cs = self.kumsumma(self.L)
        self._kesh: dict = {}

    def kumsumma(self, L):
        """Накопленные суммы потерь по строкам каждой бумаги (с нулевой строкой впереди): список (n_i+1, m)."""
        L = L.reshape(len(L), -1)
        return [np.vstack([np.zeros((1, L.shape[1])), np.cumsum(L[a:b], axis=0)]) for a, b in self.sl]

    def okno_srednie(self, cs, js, W):
        """Средняя потеря по последним W известным строкам каждой бумаги (W=None — все известные): (len(js), nt, m) и числа строк."""
        js = np.asarray(js)
        m = cs[0].shape[1]
        sredn, chislo = np.full((len(js), self.nt, m), np.nan), np.zeros((len(js), self.nt), int)
        for i in range(self.nt):
            k = self.k[js, i]
            lo = np.zeros_like(k) if W is None else np.maximum(0, k - W)
            chislo[:, i] = k - lo
            ok = chislo[:, i] > 0
            sredn[ok, i] = (cs[i][k] - cs[i][lo])[ok] / chislo[ok, i][:, None]
        return sredn, chislo

    def vesa(self, p: Pravilo, js) -> np.ndarray:
        """Веса правила на даты с номерами js (по календарю панели): (len(js), nt, 3). Дата d использует строки с tp ≤ d."""
        js = np.asarray(js)
        eq = np.full((len(js), self.nt, 3), 1 / 3)
        if p.tip in ("A1", "A2"):
            return eq
        if p.tip == "A3":
            sredn, chislo = self.okno_srednie(self.cs, js, p.W)
            Q = sredn if p.svoi else np.repeat(po_bumagam(sredn, chislo)[:, None, :], self.nt, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                w = 1.0 / Q
                w = w / w.sum(axis=-1, keepdims=True)
            return np.where(np.isfinite(w).all(axis=-1)[..., None], w, eq)
        out = np.empty_like(eq)
        for q, j in enumerate(js):
            wc, ws = self._a4_mes(int(self.m0[j]), p.W, p.log)
            out[q] = ws if p.svoi else wc
        return out

    def _stroki(self, j, W):
        parts = []
        for i, (a, _) in enumerate(self.sl):
            k = int(self.k[j, i])
            parts.append(np.arange(a + (0 if W is None else max(0, k - W)), a + k))
        return parts

    def _a4_mes(self, j0, W, log):
        """Веса A4, пересчитанные в первый торговый день месяца j0: (общие (3,), свои со стягиванием (nt,3))."""
        key = (j0, W, log)
        if key not in self._kesh:
            X = self.LF if log else self.F
            parts = self._stroki(j0, W)
            act = [i for i, p in enumerate(parts) if len(p)]
            if not act:
                self._kesh[key] = (np.full(3, 1 / 3), np.full((self.nt, 3), 1 / 3))
                return self._kesh[key]
            idx = np.concatenate([parts[i] for i in act])
            om = np.concatenate([np.full(len(parts[i]), 1.0 / (len(parts[i]) * len(act))) for i in act])
            wc = minimum_simpleksa(X[idx], self.rv[idx], om, log)
            ws = np.tile(wc, (self.nt, 1))
            for i in act:
                p = parts[i]
                wi = minimum_simpleksa(X[p], self.rv[p], np.full(len(p), 1.0 / len(p)), log)
                ws[i] = DOLYA_STYAG * wi + (1 - DOLYA_STYAG) * wc
            self._kesh[key] = (wc, ws)
        return self._kesh[key]

    def prognoz(self, p: Pravilo, Wt) -> np.ndarray:
        """Прогноз правила на строках панели по весам Wt (T, nt, 3); до MIN_ISTORIYA известных дат у A3/A4 — A2."""
        w = Wt[self.dj, self.ti]
        geo = np.exp(self.LF.mean(axis=1))
        f = np.exp((w * self.LF).sum(axis=1)) if p.log else (w * self.F).sum(axis=1)
        return np.where(self.nk[self.dj] < MIN_ISTORIYA, geo, f) if p.tip in ("A3", "A4") else f
