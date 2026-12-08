"""Правила A1–A4 и A-мета (Z03, карточка К01): список зафиксирован заранее, 30 правил, веса и выбор — шагом вперёд.

A-мета: в первый торговый день месяца — правило списка с наименьшим М17 на всех известных (tp ≤ d) прошлых строках; до 126 известных дат — A2.
`schitat(df)` принимает строки (ticker, date, tp, rv, f_harj, f_lgbm, f_xgb), `proverka_utechki` подменяет rv с tp > d и сверяет веса и прогнозы.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metr
from .smes import KOMP, MIN_ISTORIYA, OKNA_A3, OKNA_A4, Pravilo, Ryad, po_bumagam

META = "A_meta"


def spisok_pravil() -> list:
    """30 правил карточки в фиксированном порядке: A1, A2, A3 (16), A4 (12)."""
    out = [Pravilo("A1", "A1"), Pravilo("A2", "A2", log=True)]
    for W in OKNA_A3:
        for svoi in (False, True):
            for log in (False, True):
                out.append(Pravilo(f"A3_W{W}_{'svoi' if svoi else 'obshch'}_{'log' if log else 'ur'}", "A3", W, svoi, log))
    for W in OKNA_A4:
        for svoi in (False, True):
            for log in (False, True):
                out.append(Pravilo(f"A4_W{'exp' if W is None else W}_{'svoi' if svoi else 'obshch'}_{'log' if log else 'ur'}", "A4", W, svoi, log))
    return out


@dataclass
class Itog:
    R: Ryad
    pravila: list
    Wt: dict  # имя → веса (T, nt, 3)
    F: np.ndarray  # прогнозы правил (n, 30)
    f_meta: np.ndarray
    vybor: np.ndarray  # номер правила по датам календаря (T,)
    mesyatsy: pd.DataFrame

    def panel(self) -> pd.DataFrame:
        """Строки с прогнозами правил и A-меты: столбцы f_<имя> и f_A_meta."""
        d = self.R.df[["ticker", "date", "tp", "rv", "f_harj", "f_lgbm", "f_xgb"]].copy()
        d["god"] = d["date"].dt.year
        cols = {f"f_{p.imya}": self.F[:, q] for q, p in enumerate(self.pravila)}
        cols[f"f_{META}"] = self.f_meta
        return pd.concat([d, pd.DataFrame(cols, index=d.index)], axis=1)


def vybor_meta(R: Ryad, Lr: np.ndarray, imena: list):
    """Номер правила на каждую дату: в первый день месяца по М17 известной истории (tp ≤ d), до MIN_ISTORIYA дат — A2."""
    cs = R.kumsumma(Lr)
    nach = np.unique(R.m0)
    sel, m17 = {}, {}
    for j0 in nach:
        if R.nk[j0] < MIN_ISTORIYA:
            sel[j0], m17[j0] = imena.index("A2"), np.nan
        else:
            sredn, chislo = R.okno_srednie(cs, [j0], None)
            m = po_bumagam(sredn, chislo)[0]
            sel[j0], m17[j0] = int(np.argmin(m)), float(m.min())
    return np.array([sel[R.m0[j]] for j in range(R.T)]), sel, m17


def tablica_mesyacev(R, pravila, Wt, sel, m17) -> pd.DataFrame:
    rows = []
    for j0 in sorted(sel):
        p = pravila[sel[j0]]
        w = Wt[p.imya][j0].mean(axis=0)
        rows.append(dict(mesyac=str(R.D[j0])[:7], data=str(R.D[j0])[:10], izvestnyh_dat=int(R.nk[j0]), pravilo=p.imya,
                         vesa=("svoi_srednee" if p.svoi else "obshchie") if p.tip in ("A3", "A4") else "ravnye",
                         m17_istorii=m17[j0], w_harj=w[0], w_lgbm=w[1], w_xgb=w[2]))
    return pd.DataFrame(rows)


def schitat(df: pd.DataFrame) -> Itog:
    """Все 30 правил и A-мета на строках `df` (одно окно; весь календарь панели)."""
    R, pr = Ryad(df), spisok_pravil()
    js = np.arange(R.T)
    Wt = {p.imya: R.vesa(p, js) for p in pr}
    F = np.stack([R.prognoz(p, Wt[p.imya]) for p in pr], axis=1)
    imena = [p.imya for p in pr]
    vyb, sel, m17 = vybor_meta(R, metr.qlike(F, R.rv[:, None]), imena)
    f_meta = F[np.arange(len(F)), vyb[R.dj]]
    return Itog(R, pr, Wt, F, f_meta, vyb, tablica_mesyacev(R, pr, Wt, sel, m17))


def proverka_utechki(df: pd.DataFrame, daty) -> dict:
    """Подмена всех rv со строк tp > d: веса всех правил, прогнозы и выбор A-меты до даты d не должны измениться (макс. |Δ|)."""
    a = schitat(df)
    out = {"vesa": 0.0, "prognoz": 0.0, "meta": 0}
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2 = df.copy()
        m = d2["tp"].to_numpy("datetime64[ns]") > d
        d2.loc[m, "rv"] = d2.loc[m, "rv"] * 3.7 + 0.01
        b = schitat(d2)
        j = int(np.searchsorted(a.R.D, d, side="right")) - 1
        for p in a.pravila:
            out["vesa"] = max(out["vesa"], float(np.abs(a.Wt[p.imya][: j + 1] - b.Wt[p.imya][: j + 1]).max()))
        ok = a.R.dj <= j
        out["prognoz"] = max(out["prognoz"], float(np.abs(a.F[ok] - b.F[ok]).max()), float(np.abs(a.f_meta[ok] - b.f_meta[ok]).max()))
        out["meta"] += int((a.vybor[: j + 1] != b.vybor[: j + 1]).sum())
    return out


def stroki_dlya_oceny(full: pd.DataFrame, t2019: pd.DataFrame) -> pd.DataFrame:
    """Окно теста 2019: история 2017–2018 общего прогона + строки 2019 года ряда T2019 (оба — строки `v_m17`)."""
    a = full[full["v_m17"] & (full["date"].dt.year <= 2018)]
    b = t2019[t2019["v_m17"] & (t2019["date"].dt.year == 2019)]
    cols = ["ticker", "date", "tp", "rv"] + [f"f_{c}" for c in KOMP]
    return pd.concat([a[cols], b[cols]], ignore_index=True)
