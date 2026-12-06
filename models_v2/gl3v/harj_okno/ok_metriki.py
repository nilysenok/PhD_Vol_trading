"""HARJ-OKNO: показатели карточки из рядов окон. Определения — функции проекта (`common.evalq.align`, `common.m17`; тест 2019 — `harj_gl3.g3_metriki.test2019`): строки rv ≤ 0 исключает `align` у всех одинаково.
ГОД — по дате прогноза. Период А — даты прогноза 2017–2025; период Б — А плюс прогнозы 2026 с датой цели ≤ 03.02.2026 (отдельной строкой — только они). Замены фильтром — признак `repl` движка."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.harj_gl3 import g3_metriki as GM, g3_ohrana as O

from . import ok_spec as S

PERIODS = ("A", "B")


def ids(R: dict) -> list:
    """Окна, присутствующие в `R`, в порядке карточки (таблица строится по ним; базовое окно для отклонений — обязательно)."""
    if S.BASE not in R:
        raise KeyError(f"нет базового окна {S.BASE}")
    return [w for w in S.IDS if w in R]


def frames(r: dict, h: int, period: str) -> pd.DataFrame:
    """Кадр окна за период: А — ряды full (2017–2025); Б — они же плюс якорь 2026. Даты прогноза и цели не позже 03.02.2026 — иначе HeldOutError."""
    d = r["full"][h] if period == "A" else pd.concat([r["full"][h], r["y2026"][h]], ignore_index=True)
    d = d.assign(date=pd.to_datetime(d["date"]), tp=pd.to_datetime(d["tp"]))
    O.assert_limit(d["date"], f"период {period}: дата прогноза")
    O.assert_limit(d["tp"], f"период {period}: дата цели")
    if period == "A" and not d["date"].dt.year.between(S.YEARS[0], S.YEARS[-1]).all():
        raise ValueError("период А: есть дата прогноза вне 2017–2025")
    return d.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def losses(fr: pd.DataFrame, nof: bool = False) -> pd.DataFrame:
    """Потери QLIKE (date, ticker, rv, year, a); nof — по прогнозу без замен."""
    d = fr.assign(f=fr["f_nof"]) if nof else fr
    return evalq.align({"a": d[["date", "ticker", "rv", "f"]]})


def years_of(period: str) -> tuple:
    return S.YEARS if period == "A" else S.YEARS_B


def ticker_qlike(L: pd.DataFrame, years) -> pd.Series:
    return m17.per_ticker(L, ["a"], list(years))["a"]


def m17_pool(L: pd.DataFrame, years) -> float:
    return float(m17.m17(m17.per_ticker(L, ["a"], list(years)))["a"])


def year_m17(L: pd.DataFrame, years) -> pd.Series:
    """М17 года (по бумагам, внутри года), индекс — год; NaN, если в году не 17 бумаг."""
    t, _ = m17.m17_by_year(L, ["a"], list(years))
    return t["a"]


def pairs_stat(fr: pd.DataFrame) -> dict:
    """Число обучающих пар на регрессию (бумага × якорь): мин и медиана; `n_train` постоянно в пределах (бумага, якорь)."""
    n = fr.drop_duplicates(["ticker", "anchor"])["n_train"].to_numpy(float)
    return {"n_par_min": int(n.min()), "n_par_med": float(np.median(n)), "n_regressij": int(len(n))}


def repl_stat(fr: pd.DataFrame) -> dict:
    """Замены фильтром среди ВСЕХ строк ряда, включая rv ≤ 0 (единое определение с `harj_itog2` и `harj_gl3`: доля = замены / все строки ряда); число дат прогноза."""
    return {"n_zamen": int(fr["repl"].sum()), "n_strok": int(len(fr)), "dolya_zamen_pct": 100.0 * float(fr["repl"].mean()) if len(fr) else float("nan"), "n_dat": int(pd.to_datetime(fr["date"]).nunique())}


def row_period(r: dict, h: int, period: str) -> dict:
    """Строка периода; «среднее по годам» — среднее девяти годовых М17 2017–2025 в обоих периодах (неполный 2026 год в него не входит и идёт отдельной строкой)."""
    fr = frames(r, h, period)
    L, ys = losses(fr), years_of(period)
    yr = year_m17(L, ys).reindex(list(S.YEARS))
    return {"m17": m17_pool(L, ys), "m17_sred_godovykh": float(yr.mean()), "n_let": int(yr.notna().sum()), "m17_bez_zamen": m17_pool(losses(fr, True), ys), **repl_stat(fr), **pairs_stat(fr)}


def row_2026(r: dict, h: int) -> dict:
    """Строка «январь–февраль 2026»: только прогнозы якоря 2026 (`harj_gl3.g3_metriki.row_2026`: М17 — NaN, если бумаг не 17)."""
    fr = r["y2026"][h]
    g = GM.row_2026(fr)
    return {"m17": g["qlike_m17"], "m17_pul": g["qlike_pul"], "n_bumag": g["n_бумаг"], **repl_stat(fr), **pairs_stat(fr), "n_zamen_g3": g["n_замен"]}


def m17_table(R: dict) -> pd.DataFrame:
    """OKNO_M17: окно × h × период (А, Б, 2026); отклонение от базового OK.W55 того же периода и h, %."""
    rows = []
    for wid in ids(R):
        for h in S.HORIZONS:
            for p in PERIODS:
                rows.append({"okno": wid, "h": h, "period": p, **row_period(R[wid], h, p)})
            rows.append({"okno": wid, "h": h, "period": "2026", **row_2026(R[wid], h)})
    t = pd.DataFrame(rows).drop(columns=["n_zamen_g3"])
    b = t[t["okno"] == S.BASE].set_index(["h", "period"])["m17"]
    t["otkl_ot_bazy_pct"] = [100.0 * (m / b[(h, p)] - 1.0) for m, h, p in zip(t["m17"], t["h"], t["period"])]
    return t


def goda_table(R: dict) -> pd.DataFrame:
    """OKNO_GODA: М17 года (2017–2025 и 2026 янв–фев), строк, замены; годы 2020 и 2022 — те же строки (отдельно в тексте)."""
    rows = []
    for wid in ids(R):
        for h in S.HORIZONS:
            fr = frames(R[wid], h, "B")
            yr = year_m17(losses(fr), S.YEARS_B)
            for y in S.YEARS_B:
                d = fr[fr["date"].dt.year == y]
                rows.append({"okno": wid, "h": h, "god": y, "m17_goda": float(yr.get(y, np.nan)), **repl_stat(d)})
    return pd.DataFrame(rows)


def tickers_table(R: dict) -> pd.DataFrame:
    """OKNO_TIKERY: QLIKE бумаги (среднее потерь бумаги) в периодах А и Б."""
    rows = []
    for wid in ids(R):
        for h in S.HORIZONS:
            qa = ticker_qlike(losses(frames(R[wid], h, "A")), S.YEARS)
            qb = ticker_qlike(losses(frames(R[wid], h, "B")), S.YEARS_B)
            rows += [{"okno": wid, "h": h, "ticker": t, "qlike_A": float(qa[t]), "qlike_B": float(qb[t])} for t in qa.index]
    return pd.DataFrame(rows)


def test_table(R: dict) -> pd.DataFrame:
    """OKNO_T2019: тест 2019 отдельным прогоном; для каждого окна — пары на бумагу (мин, медиана), границы дат обучения, замены 2019."""
    rows = []
    for wid in ids(R):
        for h in S.HORIZONS:
            fr, lim = R[wid]["test"][h], R[wid]["test_info"][h]
            t = GM.test2019(fr, h)
            d19 = fr[pd.to_datetime(fr["date"]).dt.year == 2019]
            rows.append({"okno": wid, "h": h, "m17_test2019": t["qlike_2019"], "m17_val2018": t["qlike_2018"], "n_2019": t["n_2019"], **pairs_stat(fr), "obuchenie_ot": lim["min_date"], "obuchenie_do": lim["max_date"],
                         "cel_do": lim["max_tp"], **{k: v for k, v in repl_stat(d19).items()}})
    t = pd.DataFrame(rows)
    b = t[t["okno"] == S.BASE].set_index("h")["m17_test2019"]
    t["otkl_ot_bazy_pct"] = [100.0 * (m / b[h] - 1.0) for m, h in zip(t["m17_test2019"], t["h"])]
    return t


def pary_zameny_table(R: dict) -> pd.DataFrame:
    """OKNO_PARY_ZAMENY: окно × h × область (full | y2026 | test2019) × год даты прогноза × бумага: пар на регрессию, строк, замен."""
    rows = []
    for wid in ids(R):
        for h in S.HORIZONS:
            for scope, fr in (("full", R[wid]["full"][h]), ("y2026", R[wid]["y2026"][h]), ("test2019", R[wid]["test"][h])):
                d = fr.assign(god=pd.to_datetime(fr["date"]).dt.year)
                g = d.groupby(["god", "ticker"]).agg(n_par=("n_train", "first"), n_strok=("repl", "size"), n_zamen=("repl", "sum")).reset_index()
                g.insert(0, "scope", scope)
                g.insert(0, "h", h)
                g.insert(0, "okno", wid)
                rows.append(g)
    return pd.concat(rows, ignore_index=True)
