"""Правила Д (Z05, карточка К04): сведения, известные на дату прогноза d. Основа — A2 (равные веса в логарифмах трёх компонент, круг 1).

Вход `schitat(df)`: строки (ticker, date, tp, rv, f_harj, f_lgbm, f_xgb) и столбцы сведений d_okno, d_gap, d_g2, d_cbr (строятся `vhod` из столбцов панели).
- D1: F = F⁰ + g² на строках, где гэп приходится на день цели (d_gap = 1): в уровнях, не в ln F; параметров нет, действует с первой даты.
- D2: множитель на строках дивидендного окна (d_okno = 1) — стянутое среднее rv/f прошлых строк окна, расширяющееся; «вместо D1» (на F⁰) и «поверх D1» (на F¹).
- D3: множитель на строках с заседанием в день цели (d_cbr = 1) поверх F¹ — так же.
- Множитель m̂ = 1 + n/(n + k)·(m − 1), m = среднее rv/f по n прошлым строкам с tp ≤ d (k = 30); QLIKE-оптимальный множитель на наборе строк — среднее rv/f.
- D-мета: D1 всегда; D2 (поверх D1) и D3 — с месяца, когда их прошлый вклад в М17 (по известным строкам, tp ≤ первый день месяца) отрицателен; иначе выключены; до 126 известных дат — только D1.
Вклад = М17(с слоем) − М17(без слоя): минус — слой помогает. «Известно» решает одно место: `smes.chislo_izvestnyh` (tp ≤ d).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metr, pravila_a as A, smes as S

K_STYAG = 30
PREFIKS = "s"  # строгое правило известности (У-09); «m» — мягкое, только справочно (не кандидат)
STOLBCY_D = ("d_okno", "d_gap", "d_g2", "d_cbr")
IMENA = ("A2", "D1", "D2_vmesto", "D2_poverh", "D3", "D_meta")


def vhod(P: pd.DataFrame, pref: str | None = None) -> pd.DataFrame:
    """Строки для расчёта: ядро панели и сведения по правилу `pref` (по умолчанию `PREFIKS`); дивиденд берётся только из div_<pref>_*."""
    pref = PREFIKS if pref is None else pref
    d = P[["ticker", "date", "tp", "rv", "f_harj", "f_lgbm", "f_xgb"]].copy()
    d["d_okno"], d["d_gap"], d["d_g2"] = P[f"div_{pref}_okno"], P[f"div_{pref}_gap_tp"], P[f"div_{pref}_g2"]
    d["d_cbr"] = P["cbr_okno"]
    return d.reset_index(drop=True)


def proverka_izvestnosti(P: pd.DataFrame, d: pd.DataFrame) -> int:
    """Сколько значений сведений во входе `d` не совпало со строгими столбцами div_s_* панели `P` (0 — дивиденд взят только по строгому правилу)."""
    return int((P["div_s_okno"].to_numpy() != d["d_okno"].to_numpy()).sum() + (P["div_s_gap_tp"].to_numpy() != d["d_gap"].to_numpy()).sum()
               + (P["div_s_g2"].to_numpy() != d["d_g2"].to_numpy()).sum())


def d1(F0, gap, g2) -> np.ndarray:
    """F¹ = F⁰ + g² на строках гэпа дня цели (в уровнях); g² < 0 или нечисло — отказ."""
    F0, gap, g2 = (np.asarray(x, float) for x in (F0, gap, g2))
    if not np.isfinite(g2).all() or (g2 < 0).any():
        raise ValueError("g²: нечисло или отрицательное значение")
    return F0 + np.where(gap == 1, g2, 0.0)


def mnozhitel(R: S.Ryad, f_in, maska, k: int = K_STYAG) -> np.ndarray:
    """Множитель m̂ на строках маски (на остальных 1): стянутое среднее rv/f_in по строкам маски с tp ≤ d строки (всех бумаг); нет прошлых строк — 1."""
    m = np.ones(len(R.df))
    idx = np.flatnonzero(np.asarray(maska))
    if not len(idx):
        return m
    tp, d = R.tp[idx], R.D[R.dj[idx]]
    o = np.argsort(tp, kind="stable")
    cs = np.concatenate([[0.0], np.cumsum((R.rv[idx] / np.asarray(f_in, float)[idx])[o])])
    n = S.chislo_izvestnyh(tp[o], d)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, cs[n] / np.maximum(n, 1), 1.0)
    m[idx] = 1.0 + n / (n + k) * (mean - 1.0)
    return m


def vklad_istorii(R: S.Ryad, f_s, f_bez):
    """М17(с) − М17(без) по известным строкам (tp ≤ d) на первый день каждого месяца: (номера дней, вклад). Минус — слой помогает."""
    dL = metr.qlike(f_s, R.rv) - metr.qlike(f_bez, R.rv)
    nach = np.unique(R.m0)
    sredn, chislo = R.okno_srednie(R.kumsumma(dL), nach, None)
    return nach, S.po_bumagam(sredn, chislo)[:, 0]


def vklyuchen(vkl, nk) -> np.ndarray:
    """Слой включён в месяце: известных дат ≥ 126 и прошлый вклад конечен и отрицателен."""
    vkl = np.asarray(vkl, float)
    return (np.asarray(nk) >= S.MIN_ISTORIYA) & np.isfinite(vkl) & (vkl < 0)


@dataclass
class Itog:
    R: S.Ryad
    F: dict  # имя → прогнозы на строках R.df
    mesyatsy: pd.DataFrame

    def panel(self) -> pd.DataFrame:
        d = self.R.df[["ticker", "date", "tp", "rv", "f_harj", "f_lgbm", "f_xgb", *STOLBCY_D]].copy()
        return pd.concat([d, pd.DataFrame({f"f_{k}": v for k, v in self.F.items()}, index=d.index)], axis=1)


def schitat(df: pd.DataFrame) -> Itog:
    """Все варианты К04 на строках `df` (одно окно, весь календарь)."""
    R = S.Ryad(df)
    a2 = A.spisok_pravil()[1]
    F0 = R.prognoz(a2, R.vesa(a2, np.arange(R.T)))
    okno, cbr = R.df["d_okno"].to_numpy() == 1, R.df["d_cbr"].to_numpy() == 1
    F1 = d1(F0, R.df["d_gap"], R.df["d_g2"])
    m2i, m2, m3 = mnozhitel(R, F0, okno), mnozhitel(R, F1, okno), mnozhitel(R, F1, cbr)
    nach, v2 = vklad_istorii(R, F1 * m2, F1)
    _, v3 = vklad_istorii(R, F1 * m3, F1)
    on2, on3 = vklyuchen(v2, R.nk[nach]), vklyuchen(v3, R.nk[nach])
    mes = np.searchsorted(nach, R.m0[R.dj])
    meta = F1 * np.where(on2[mes] & okno, m2, 1.0) * np.where(on3[mes] & cbr, m3, 1.0)
    F = {"A2": F0, "D1": F1, "D2_vmesto": F0 * m2i, "D2_poverh": F1 * m2, "D3": F1 * m3, "D_meta": meta}
    tab = pd.DataFrame(dict(mesyac=[str(R.D[j])[:7] for j in nach], data=[str(R.D[j])[:10] for j in nach], izvestnyh_dat=R.nk[nach].astype(int),
                            vklad_D2=v2, vklad_D3=v3, D2_vklyuchen=on2.astype(int), D3_vklyuchen=on3.astype(int)))
    return Itog(R, F, tab)


def utechka(df: pd.DataFrame, daty) -> float:
    """Подмена всех rv со строк tp > d: макс. |Δ| прогнозов всех вариантов на строках с датой ≤ d (должно быть 0)."""
    a, out = schitat(df), 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2 = df.copy()
        m = d2["tp"].to_numpy("datetime64[ns]") > d
        d2.loc[m, "rv"] = d2.loc[m, "rv"] * 3.7 + 0.01
        b = schitat(d2)
        ok = a.R.df["date"].to_numpy("datetime64[ns]") <= d
        for k in a.F:
            out = max(out, float(np.abs(a.F[k][ok] - b.F[k][ok]).max()))
    return out
