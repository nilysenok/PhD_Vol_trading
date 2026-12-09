"""Z45, К23 (часть А): слой Сг — сезонное слагаемое дивидендного гэпа (кандидат; поверх Г19д).

Метка строки (бумага, d, tp): у бумаги был дивидендный гэп G из набора основы, состоявшийся и известный на d (G ≤ d, дата известности по правилу основы ≤ d), его годовщина A (ближайшая сессия к G + 1 год) в пределах ±10 сессий от tp,
и на d по правилам основы (D1, Дс) не известен ни один другой гэп бумаги с днём гэпа в пределах ±60 сессий от A. Два прошлогодних гэпа в окне — ближайший по годовщине (при равенстве — более ранний).
На помеченной строке к прогнозу основы добавляется q·c·g²(прошлый): g² — записанное в панели основы `div_s_g2` на строке (бумага, tp = G); c — `dk_c` основы строки; q = (попаданий + 1)/(помеченных + 21) по помеченным строкам ленты с tp < первого дня месяца даты d
(все бумаги, один горизонт; пересчёт раз в месяц; попадание — tp день гэпа, известного к tp). Контроль — годовщина, сдвинутая на 60 сессий вперёд. Выбранные чтения — `GATES_Z45.md`.
Мутации — функции-крючки: `godovshchina` и `proshlyj_izvesten` ((а) — метка по гэпу текущего года, состоявшемуся или нет), `data_novogo` ((б) — дата по своду вместо правила известности), `granica_q` ((в) — q со строками tp > d), `vybrat_gap_g2` ((г) — g² текущего гэпа).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_ds as DS

OKNO_METKI, OKNO_NOVOGO, PRIOR_N, SDVIG_KONTROL = 10, 60, 21, 60
BEZ_GODOVSHCHINY = -10**9


def blizhajshaya(t, cal) -> int:
    """Индекс ближайшей к дате `t` сессии календаря `cal`; при равном удалении — более ранней."""
    t, j = np.datetime64(t, "ns"), int(np.searchsorted(cal, np.datetime64(t, "ns")))
    if j == 0 or j == len(cal):
        return min(j, len(cal) - 1)
    return j - 1 if t - cal[j - 1] <= cal[j] - t else j


def godovshchina(G, cal) -> int:
    """Индекс годовщины гэпа G: сессия, ближайшая к той же календарной дате через год (29.02 → 28.02); дата позже последней сессии календаря — -1 (годовщины в календаре нет, метки нет; без этого годовщина «прилипала» к последней сессии).
    Мутация (а) — сам день гэпа (гэп текущего года)."""
    t = pd.Timestamp(G) + pd.DateOffset(years=1)
    return -1 if np.datetime64(t, "ns") > cal[-1] else blizhajshaya(t, cal)


def proshlyj_izvesten(G, ann, d) -> np.ndarray:
    """Прошлогодний гэп состоялся и известен по правилу основы на d: G ≤ d и дата известности ≤ d. Мутация (а) — без проверки (гэп будущего)."""
    return (np.datetime64(G, "ns") <= d) & (np.datetime64(ann, "ns") <= d)


def data_novogo(e: pd.DataFrame) -> np.ndarray:
    """Дата известности события по правилу основы (`announce_pit` слоёв D1 и Дс). Мутация (б) — дата по своду (`svod_pit`)."""
    return e["announce_pit"].to_numpy("datetime64[ns]")


def granica_q(nachalo, d) -> np.ndarray:
    """q по строкам с tp < первого дня месяца даты d (пересчёт раз в месяц; tp ≤ d). Мутация (в) — граница в далёком будущем (строки tp > d)."""
    return nachalo


def vybrat_gap_g2(G_proshlyj, G_tekushchij):
    """Гэп, чьё g² берётся: прошлогодний. Мутация (г) — ближайший гэп окна текущего года (если есть)."""
    return G_proshlyj


def sobytiya_sg(raw: pd.DataFrame, cal, S: pd.DataFrame) -> pd.DataFrame:
    """События набора основы Г19д (`pravila_ds.sobytiya_ds`: день гэпа, дата известности по правилу) и `svod_pit` — дата по своду (до `with_approval` и Дс; нужна только мутации (б))."""
    svod = raw[["ticker", "record_date", "announce_pit"]].rename(columns={"announce_pit": "svod_pit"}).drop_duplicates(["ticker", "record_date"])
    return DS.sobytiya_ds(raw, cal, S).merge(svod, on=["ticker", "record_date"], how="left")


def _metki_bumagi(tp_i: np.ndarray, d: np.ndarray, e: pd.DataFrame, sv: pd.Series, cal, sdvig: int) -> dict:
    """Метка, прошлогодний гэп и гэп, чьё g² берётся, для строк одной бумаги (`tp_i` — индекс tp в календаре, `e` — события бумаги, `sv` — g² панели по tp)."""
    n, kmax = len(tp_i), len(cal) - 1
    gaps = e.groupby("gap")["announce_pit"].min()
    Gs, ann = gaps.index.to_numpy("datetime64[ns]"), gaps.to_numpy("datetime64[ns]")
    A0 = np.array([godovshchina(g, cal) for g in Gs], int)
    A = np.where((A0 >= 0) & (A0 + sdvig <= kmax), A0 + sdvig, BEZ_GODOVSHCHINY)  # годовщина (сдвинутая — для контроля) вне календаря — метки нет
    pan = np.isin(Gs, sv.index.to_numpy("datetime64[ns]"))
    best, kb = np.full(n, 10**9), np.full(n, -1)
    for k in range(len(Gs)):
        diff = np.abs(tp_i - A[k])
        ok = pan[k] & (diff <= OKNO_METKI) & np.asarray(proshlyj_izvesten(Gs[k], ann[k], d)) & (diff < best)
        best, kb = np.where(ok, diff, best), np.where(ok, k, kb)
    mk = kb >= 0
    Ab, Gb = A[np.maximum(kb, 0)], Gs[np.maximum(kb, 0)]
    Ei, Eg, Ea = np.array([blizhajshaya(g, cal) for g in e["gap"]], int), e["gap"].to_numpy("datetime64[ns]"), data_novogo(e)
    snyat, cur, curd = np.zeros(n, bool), np.full(n, np.datetime64("NaT"), "datetime64[ns]"), np.full(n, 10**9)
    for j in range(len(e)):
        di = np.abs(Ei[j] - Ab)
        v = mk & (di <= OKNO_NOVOGO) & (Eg[j] != Gb)
        snyat |= v & (Ea[j] <= d)
        b = v & (di < curd)
        curd, cur = np.where(b, di, curd), np.where(b, Eg[j], cur)
    sel = np.asarray(vybrat_gap_g2(Gb, np.where(np.isnat(cur), Gb, cur)), "datetime64[ns]")
    g2 = sv.reindex(sel).to_numpy(float)
    return dict(metka=mk & ~snyat, G=np.where(mk, Gb, np.datetime64("NaT")), g2=np.where(mk & ~snyat, np.nan_to_num(g2), 0.0))


def metki(P: pd.DataFrame, ev: pd.DataFrame, cal, sdvig: int = 0) -> dict:
    """Метки строк `P` (ticker, date, tp, div_s_g2) по событиям `ev` (`sobytiya_sg`) и календарю `cal`; `sdvig` — сдвиг годовщины в сессиях (контроль — `SDVIG_KONTROL`).
    Возвращает по строкам: `metka`, `G` (прошлогодний гэп), `g2` (g² прошлого; 0 вне метки), `popal` (tp — день гэпа, известного к tp), `gap_tp` (tp — день гэпа любого события), `izv_gap` (дата известности события с гэпом tp)."""
    n, tk = len(P), P["ticker"].to_numpy()
    out = dict(metka=np.zeros(n, bool), G=np.full(n, np.datetime64("NaT"), "datetime64[ns]"), g2=np.zeros(n), izv_gap=np.full(n, np.datetime64("NaT"), "datetime64[ns]"))
    tp, d = P["tp"].to_numpy("datetime64[ns]"), P["date"].to_numpy("datetime64[ns]")
    for t in np.unique(tk):
        i, e = np.flatnonzero(tk == t), ev[ev["ticker"] == t]
        if e.empty:
            continue
        sv = pd.Series(P["div_s_g2"].to_numpy(float)[i], index=pd.DatetimeIndex(tp[i]))
        sv = sv[~sv.index.duplicated()]
        r = _metki_bumagi(np.searchsorted(cal, tp[i]), d[i], e, sv, cal, sdvig)
        for k in ("metka", "G", "g2"):
            out[k][i] = r[k]
        out["izv_gap"][i] = pd.Series(e.groupby("gap")["announce_pit"].min()).reindex(pd.DatetimeIndex(tp[i])).to_numpy("datetime64[ns]")
    out["gap_tp"] = ~np.isnat(out["izv_gap"])
    out["popal"] = out["gap_tp"] & (out["izv_gap"] <= tp)
    return out


def q_vpered(date, tp, metka, popal) -> tuple:
    """q = (попаданий + 1)/(помеченных + 21) шагом вперёд: помеченные строки с tp < первого дня месяца даты строки (`granica_q`); возвращает (q, n помеченных, a попаданий) по строкам."""
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    gr = np.asarray(granica_q(date.astype("datetime64[M]").astype("datetime64[ns]"), date), "datetime64[ns]")
    i = np.flatnonzero(metka)
    o = i[np.argsort(tp[i], kind="stable")]
    cum = np.concatenate([[0], np.cumsum(np.asarray(popal, bool)[o])])
    k = np.searchsorted(tp[o], gr, side="left")
    return (cum[k] + 1.0) / (k + PRIOR_N), k, cum[k]


def sloj(P: pd.DataFrame, ev: pd.DataFrame, cal, c, sdvig: int = 0) -> dict:
    """Слагаемое слоя Сг по строкам `P`: `term` = q·c·g²(прошлый) на помеченных (иначе 0), плюс составляющие `metki` и q, n, a."""
    m = metki(P, ev, cal, sdvig)
    q, n, a = q_vpered(P["date"], P["tp"], m["metka"], m["popal"])
    return m | dict(q=q, n=n, a=a, term=np.where(m["metka"], q * np.asarray(c, float) * m["g2"], 0.0))
