"""Правила пула P1, P2, P4 и P-мета (Z05, лист П, карточка К02): веса и выбор — шагом вперёд, на дату d только строки с tp ≤ d.

Пул — столбцы `f_*` расширенной панели (`sostav`). P1 — равные веса в логарифмах; P2 — веса w ≥ 0, Σw = 1, минимум QLIKE смеси
(окно {504, расширяющееся} × {уровни, логарифмы}, общие для бумаг, пересчёт в первый день месяца); P4 — равные веса в логарифмах по
k ∈ {3, 5} рядам с наименьшим прошлым М17. P-мета — раз в месяц правило списка A2, P1, P2×4, P4×2 с наименьшим прошлым М17.
Календарь и «известно» — `smes.Ryad` (`smes.chislo_izvestnyh` — единственное место решения «известно»). До 126 известных дат
на дату пересмотра (месяц) любое правило — P1 (умолчание: карточка называет его только для меты).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import metr
from .smes import MIN_ISTORIYA, Ryad, po_bumagam

BAZA = ("f_harj", "f_lgbm", "f_xgb")
DOP = ("f_xgb_opora", "f_st", "f_harj_ras", "f_harj_toch", "f_harj_k11", "f_gru", "f_lstm")
OKNA = (504, None)
K_P4 = (3, 5)
IMENA = ["A2", "P1"] + [f"P2_W{'exp' if W is None else W}_{'log' if lg else 'ur'}" for W in OKNA for lg in (False, True)] + [f"P4_k{k}" for k in K_P4]
META = "P_meta"


def sostav(h: int) -> list:
    """Пул карточки К02 для горизонта h: базовые, опоры без деревьев, HAR-C (h5, h22), LightGBM без сигнала (h22), прогнозы соседних горизонтов."""
    c = list(BAZA) + list(DOP)
    if h >= 5:
        c.append("f_harc")
    if h == 22:
        c.append("f_lgbm_bs")
    for g in (1, 5):
        if g < h:
            c += [f"f_h{g}_{x}" for x in ("harj", "lgbm", "xgb", "xgb_opora")]
    return c


def minimum_simpleksa_k(X, rv, om, log: bool) -> np.ndarray:
    """Веса w ≥ 0, Σw = 1 с минимумом Σ om·(rv/f + ln f); f = X·w (уровни) или exp(X·w) (логарифмы, X = ln f). Старт — равные веса."""
    K = X.shape[1]
    if K == 1:
        return np.ones(1)
    s = float(np.dot(om, rv))
    r = rv / s
    X = X - np.log(s) if log else X / s  # масштаб: минимизатор не меняется

    def fg(w):
        z = np.einsum("ij,j->i", X, w)
        if log:
            e = r * np.exp(-z)
            return float(np.dot(om, e + z)), np.einsum("ij,i->j", X, om * (1.0 - e))
        q = r / z
        return float(np.dot(om, q + np.log(z))), np.einsum("ij,i->j", X, om * (1.0 - q) / z)

    w0 = np.full(K, 1.0 / K)
    res = minimize(fg, w0, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * K, options=dict(maxiter=400, ftol=1e-14),
                   constraints=[dict(type="eq", fun=lambda w: w.sum() - 1.0, jac=lambda w: np.ones(K))])
    w = np.clip(res.x, 0.0, None)
    w = w / w.sum()
    return w if fg(w)[0] <= fg(w0)[0] else w0


@dataclass
class Itog:
    P: "Pul"
    F: np.ndarray  # прогнозы кандидатов (n, 8) в порядке IMENA
    f_meta: np.ndarray
    vybor: np.ndarray  # номер кандидата по датам календаря (T,)
    vesa: dict  # имя правила → {j0: веса (K,)}
    mesyatsy: pd.DataFrame

    def panel(self) -> pd.DataFrame:
        d = self.P.df[["ticker", "date", "tp", "rv"] + list(BAZA)].copy()
        d["god"] = d["date"].dt.year
        cols = {f"f_{p}": self.F[:, q] for q, p in enumerate(IMENA)}
        cols[f"f_{META}"] = self.f_meta
        return pd.concat([d, pd.DataFrame(cols, index=d.index)], axis=1)


class Pul:
    def __init__(self, df: pd.DataFrame, cols):
        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
        cols = list(cols)
        if len(df) == 0:
            raise ValueError("пустая лента")
        if df.duplicated(["ticker", "date"]).any():
            raise ValueError("повтор (ticker, date)")
        X = df[list(dict.fromkeys(cols + list(BAZA)))].to_numpy(float)
        if not (np.isfinite(X).all() and (X > 0).all()):
            raise ValueError("прогноз пула не число или ≤ 0: QLIKE не определён")
        if not (np.isfinite(df["rv"]).all() and (df["rv"] > 0).all()) or not (df["tp"] > df["date"]).all():
            raise ValueError("rv ≤ 0 или не число, либо tp ≤ date")
        self.df, self.cols = df, cols
        self.R = Ryad(df[["ticker", "date", "tp", "rv", *BAZA]])
        self.rv, self.X = self.R.rv, df[cols].to_numpy(float)
        self.LX = np.log(self.X)
        self.cs = self.R.kumsumma(metr.qlike(self.X, self.rv[:, None]))
        self.nach = np.unique(self.R.m0)
        self._kesh: dict = {}

    def stroki(self, j: int, W):
        """Номера строк последних W известных (tp ≤ D[j]) строк каждой бумаги и веса М17 1/(n_i·число бумаг)."""
        R = self.R
        parts = [np.arange(a + (0 if W is None else max(0, int(R.k[j, i]) - W)), a + int(R.k[j, i])) for i, (a, _) in enumerate(R.sl)]
        act = [p for p in parts if len(p)]
        if not act:
            return np.zeros(0, int), np.zeros(0)
        return np.concatenate(act), np.concatenate([np.full(len(p), 1.0 / (len(p) * len(act))) for p in act])

    def ves_p2(self, j0: int, W, log: bool) -> np.ndarray:
        key = ("p2", j0, W, log)
        if key not in self._kesh:
            idx, om = self.stroki(j0, W)
            self._kesh[key] = minimum_simpleksa_k((self.LX if log else self.X)[idx], self.rv[idx], om, log) if len(idx) else self.ravnye()
        return self._kesh[key]

    def ves_p4(self, j0: int, k: int) -> np.ndarray:
        sredn, chislo = self.R.okno_srednie(self.cs, [j0], None)
        m = po_bumagam(sredn, chislo)[0]
        w = np.zeros(len(self.cols))
        w[np.argsort(m, kind="stable")[:k]] = 1.0 / k
        return w

    def ravnye(self) -> np.ndarray:
        return np.full(len(self.cols), 1.0 / len(self.cols))

    def vesa_pravila(self, imya: str) -> dict:
        """Веса правила P2/P4 по первым дням месяцев; до MIN_ISTORIYA известных дат на дату пересмотра — равные (P1)."""
        out = {}
        for j0 in self.nach:
            j0 = int(j0)
            if self.R.nk[j0] < MIN_ISTORIYA:
                out[j0] = self.ravnye()
            elif imya.startswith("P4"):
                out[j0] = self.ves_p4(j0, int(imya[4:]))
            else:
                out[j0] = self.ves_p2(j0, None if "Wexp" in imya else int(imya.split("_W")[1].split("_")[0]), imya.endswith("log"))
        return out

    def prognoz(self, w_mes: dict, log: bool) -> np.ndarray:
        """Прогноз по весам первых дней месяцев: строка берёт веса месяца своей даты; месяц, начатый до MIN_ISTORIYA известных дат, — P1."""
        Wt = np.stack([w_mes[int(j0)] for j0 in self.R.m0])  # (T, K): j0 месяца каждой даты календаря
        W = Wt[self.R.dj]
        f = np.exp(np.einsum("ij,ij->i", W, self.LX)) if log else np.einsum("ij,ij->i", W, self.X)
        return np.where(self.R.nk[self.R.m0[self.R.dj]] < MIN_ISTORIYA, np.exp(self.LX.mean(axis=1)), f)

    def vybor_meta(self, Lr: np.ndarray):
        """Кандидат на каждую дату: в первый день месяца по М17 известной истории (tp ≤ d), до MIN_ISTORIYA дат — P1."""
        cs = self.R.kumsumma(Lr)
        sel, m17 = {}, {}
        for j0 in self.nach:
            j0 = int(j0)
            if self.R.nk[j0] < MIN_ISTORIYA:
                sel[j0], m17[j0] = IMENA.index("P1"), np.nan
            else:
                sredn, chislo = self.R.okno_srednie(cs, [j0], None)
                m = po_bumagam(sredn, chislo)[0]
                sel[j0], m17[j0] = int(np.argmin(m)), float(m.min())
        return np.array([sel[int(self.R.m0[j])] for j in range(self.R.T)]), sel, m17

    def schitat(self) -> Itog:
        R = self.R
        vesa = {p: self.vesa_pravila(p) for p in IMENA[2:]}
        geo = np.exp(self.LX.mean(axis=1))
        F = np.stack([np.exp(R.LF.mean(axis=1)), geo] + [self.prognoz(vesa[p], p.endswith("log") or p.startswith("P4")) for p in IMENA[2:]], axis=1)
        vyb, sel, m17 = self.vybor_meta(metr.qlike(F, self.rv[:, None]))
        f_meta = F[np.arange(len(F)), vyb[R.dj]]
        rows = [dict(mesyac=str(R.D[j0])[:7], data=str(R.D[j0])[:10], izvestnyh_dat=int(R.nk[j0]), pravilo=IMENA[s], m17_istorii=m17[j0]) for j0, s in sorted(sel.items())]
        return Itog(self, F, f_meta, vyb, vesa, pd.DataFrame(rows))

    def p2_bez(self, imya_komponenty: str) -> np.ndarray:
        """P2 расширяющееся, уровни, пул без одной компоненты (справочно): прогноз на строках."""
        if imya_komponenty not in self.cols:
            raise ValueError(f"{imya_komponenty} нет в пуле")
        sub = Pul(self.df, [c for c in self.cols if c != imya_komponenty])
        return sub.prognoz(sub.vesa_pravila("P2_Wexp_ur"), False)


def proverka_utechki(df: pd.DataFrame, cols, daty) -> dict:
    """Подмена всех rv со строк tp > d: веса P2/P4 по месяцам до d, прогнозы кандидатов и меты на датах ≤ d и выбор меты не должны измениться."""
    a = Pul(df, cols).schitat()
    out = {"vesa": 0.0, "prognoz": 0.0, "meta": 0}
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2 = df.copy()
        m = d2["tp"].to_numpy("datetime64[ns]") > d
        d2.loc[m, "rv"] = d2.loc[m, "rv"] * 3.7 + 0.01
        b = Pul(d2, cols).schitat()
        j = int(np.searchsorted(a.P.R.D, d, side="right")) - 1
        for p in IMENA[2:]:
            for j0, w in a.vesa[p].items():
                if j0 <= j:
                    out["vesa"] = max(out["vesa"], float(np.abs(w - b.vesa[p][j0]).max()))
        ok = a.P.R.dj <= j
        out["prognoz"] = max(out["prognoz"], float(np.abs(a.F[ok] - b.F[ok]).max()), float(np.abs(a.f_meta[ok] - b.f_meta[ok]).max()))
        out["meta"] += int((a.vybor[: j + 1] != b.vybor[: j + 1]).sum())
    return out
