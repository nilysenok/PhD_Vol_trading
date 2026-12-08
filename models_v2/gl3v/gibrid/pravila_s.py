"""Слой С (Z07, лист круга 4, карточка К07): кризисный режим — сдвиг прогноза h5 и h22 к быстрому прогнозу h1 той же даты; вариант С2.

Порядок: Г4 = В2(С(Э(Д(пул)))). Всё в прогнозе на дату d оценено по данным с датой ≤ d и по строкам с `tp` ≤ d (`smes.chislo_izvestnyh` — единственное место решения «известно»).
- Состояние стресса на дату d: `s_rynok_otkl` (общий для даты) выше своего квантиля 0,95 по датам ≤ d (расширяющееся окно, не менее 252 дат; раньше стресса нет).
- В стрессе ln F = (1 − w)·ln F_h + w·ln F_h1, F_h1 — Э горизонта h1 (с Д своего горизонта) на ту же дату d и бумагу; вне стресса прогноз не меняется; на h1 слой пуст.
- w ∈ [0, 1] — минимум QLIKE на известных строках стресса (вес строки 1/(P·n бумаги)), расширяющееся окно, пересчёт в первую дату месяца; w·n/(n + 500); n < 100 — w = 0.
- С2: P2 (расширяющееся, уровни) с двумя наборами весов — по строкам стресса (стянуты к общим долей n/(n + 500)) и по остальным; в Э заменяет член P2_Wexp_ur.
- Контроль к2: флаг стресса, циклически сдвинутый по датам на 250.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_p as PP, smes as S

KVANTIL, MIN_DAT, K_STYAG_W, MIN_STROK, SDVIG_K2 = 0.95, 252, 500, 100, 250


def kvantil_rastushchij(s, q: float = KVANTIL, min_dat: int = MIN_DAT) -> np.ndarray:
    """Квантиль q по значениям s[0..i] для каждого i (расширяющееся окно, по датам ≤ d); пока значений меньше `min_dat` — NaN."""
    return pd.Series(np.asarray(s, float)).expanding(min_periods=min_dat).quantile(q).to_numpy()


def sostoyanie_dat(s_dat, q: float = KVANTIL, min_dat: int = MIN_DAT) -> np.ndarray:
    """Флаг стресса по датам (s_dat — по возрастанию дат): значение выше квантиля прошлого; нет квантиля — нет стресса."""
    s = np.asarray(s_dat, float)
    g = kvantil_rastushchij(s, q, min_dat)
    return np.isfinite(g) & np.isfinite(s) & (s > g)


def flagi(date, s_row, sdvig: int = 0):
    """Флаг стресса по строкам: (флаг строк, даты, флаг дат). `s_row` общий для даты; sdvig ≠ 0 — контроль: флаг дат циклически сдвинут (np.roll) на sdvig дат."""
    d = pd.DataFrame({"date": np.asarray(date, "datetime64[ns]"), "s": np.asarray(s_row, float)})
    if (d.groupby("date")["s"].nunique(dropna=False) > 1).any():
        raise ValueError("s_rynok_otkl не общий для даты")
    g = d.groupby("date")["s"].first().sort_index()
    fl = sostoyanie_dat(g.to_numpy())
    if sdvig:
        fl = np.roll(fl, sdvig)
    dat = g.index.to_numpy("datetime64[ns]")
    return fl[np.searchsorted(dat, d["date"].to_numpy())], dat, fl


def om_bumag(ti) -> np.ndarray:
    """Вес строки 1/(P·n бумаги): P — число бумаг в наборе, n — число строк бумаги в наборе."""
    ti = np.asarray(ti, int)
    cnt = np.bincount(ti)
    return 1.0 / ((cnt > 0).sum() * cnt[ti])


def vybor_w(a, b, rv, om, iters: int = 60) -> float:
    """w ∈ [0, 1] с минимумом Σ om·QLIKE(exp((1 − w)·a + w·b), rv); a = ln F_h, b = ln F_h1. Потеря выпукла по w — дихотомия по знаку производной."""
    a, b, rv, om = (np.asarray(x, float) for x in (a, b, rv, om))
    d = b - a

    def g(w):
        return float(np.dot(om * (1.0 - rv * np.exp(-(a + w * d))), d))

    if g(0.0) >= 0.0:
        return 0.0
    if g(1.0) <= 0.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if g(mid) > 0.0 else (mid, hi)
    return 0.5 * (lo + hi)


def pervye_daty_mesyacev(date) -> np.ndarray:
    """Первая дата месяца в календаре строк — для каждой строки (пересчёт весов раз в месяц)."""
    D = np.unique(np.asarray(date, "datetime64[ns]"))
    ym = pd.DatetimeIndex(D).year * 100 + pd.DatetimeIndex(D).month
    m0 = pd.Series(D).groupby(np.asarray(ym)).transform("min").to_numpy("datetime64[ns]")
    return m0[np.searchsorted(D, np.asarray(date, "datetime64[ns]"))]


def vesa_w(ti, date, tp, rv, a, b, flag, min_strok: int = MIN_STROK, k: float = K_STYAG_W):
    """w по месяцам: на первую дату d0 месяца — минимум QLIKE по известным (tp ≤ d0) строкам стресса, стянутый w·n/(n + k); n < min_strok — 0.

    Возвращает (w, w_сырой, n) по строкам (значение месяца строки) и таблицу месяцев."""
    ti, rv, a, b, flag = (np.asarray(x) for x in (ti, rv, a, b, flag))
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    r0 = pervye_daty_mesyacev(date)
    starts = np.unique(r0)
    idx = np.flatnonzero(flag.astype(bool) & np.isfinite(a) & np.isfinite(b))
    o = idx[np.argsort(tp[idx], kind="stable")]
    cnt = S.chislo_izvestnyh(tp[o], starts)
    wr, ws = np.zeros(len(starts)), np.zeros(len(starts))
    for j, n in enumerate(cnt):
        if n >= min_strok:
            sel = o[:n]
            wr[j] = vybor_w(a[sel], b[sel], rv[sel], om_bumag(ti[sel]))
            ws[j] = wr[j] * n / (n + k)
    pos = np.searchsorted(starts, r0)
    tab = pd.DataFrame(dict(mesyac=[str(x)[:7] for x in starts], data=[str(x)[:10] for x in starts], n_izvestnyh=cnt.astype(int), w_syroj=wr, w=ws))
    return ws[pos], wr[pos], cnt[pos].astype(int), tab


def bystryj_prognoz(df: pd.DataFrame, e1: pd.DataFrame, sdvig: int = 0) -> np.ndarray:
    """Быстрый прогноз h1 (Э с Д своего горизонта) на ту же дату и бумагу строки; нет строки h1 — NaN. sdvig ≠ 0 — мутация «с даты d + sdvig» (в коде не используется)."""
    e = e1.sort_values(["ticker", "date"]).copy()
    if sdvig:
        e["f"] = e.groupby("ticker")["f"].shift(-sdvig)
    s = e.set_index(["ticker", "date"])["f"]
    return s.reindex(pd.MultiIndex.from_frame(df[["ticker", "date"]])).to_numpy(float)


def sloj_s(ti, date, tp, rv, F, e1, flag, min_strok: int = MIN_STROK, k: float = K_STYAG_W) -> dict:
    """Слой С: F — прогноз Э на строках, e1 — быстрый прогноз (NaN — нет), flag — стресс строк. Возвращает прогноз, w по строкам и таблицу месяцев."""
    F, e1 = np.asarray(F, float), np.asarray(e1, float)
    if not (np.isfinite(F).all() and (F > 0).all()):
        raise ValueError("прогноз не число или ≤ 0")
    ok = np.isfinite(e1) & (e1 > 0)
    a, b = np.log(F), np.log(np.where(ok, e1, 1.0))
    w, wr, n, tab = vesa_w(ti, date, tp, rv, a, b, np.asarray(flag, bool) & ok, min_strok, k)
    m = np.asarray(flag, bool) & ok
    return dict(F=np.exp(np.where(m, (1.0 - w) * a + w * b, a)), w=np.where(m, w, 0.0), w_syroj=wr, n=n, mesyacy=tab)


def c2_prognoz(pul: PP.Pul, flag, k: float = K_STYAG_W) -> np.ndarray:
    """С2: прогноз P2 (расширяющееся, уровни) с двумя наборами весов; `pul` — пул на исправленных (Д) рядах, `flag` — стресс строк (порядок строк `pul.df`)."""
    R, flag = pul.R, np.asarray(flag, bool)
    ti = R.ti
    Wst, Wot = {}, {}
    for j0 in (int(x) for x in pul.nach):
        wc = pul.ves_p2(j0, None, False)
        if R.nk[j0] < S.MIN_ISTORIYA:
            Wst[j0] = Wot[j0] = wc
            continue
        idx, _ = pul.stroki(j0, None)
        sub = {}
        for nm, s in (("st", flag[idx]), ("ot", ~flag[idx])):
            ix = idx[s]
            sub[nm] = PP.minimum_simpleksa_k(pul.X[ix], pul.rv[ix], om_bumag(ti[ix]), False) if len(ix) else wc
        n = int(flag[idx].sum())
        Wst[j0], Wot[j0] = (n / (n + k)) * sub["st"] + (1.0 - n / (n + k)) * wc, sub["ot"]
    j0r = R.m0[R.dj]
    Wr = np.where(flag[:, None], np.stack([Wst[int(j)] for j in j0r]), np.stack([Wot[int(j)] for j in j0r]))
    f = np.einsum("ij,ij->i", Wr, pul.X)
    return np.where(R.nk[j0r] < S.MIN_ISTORIYA, np.exp(pul.LX.mean(axis=1)), f)
