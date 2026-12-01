"""Р8c-CAL (архитектор), общие загрузчики диагностики календаря заранее известных событий (кроме дивидендов).

Только данные репозитория (толкование (131)): `data/calendar/*.csv`, `data/events.csv`, торговый календарь, бары M10 dev.
Любая дата события / календаря >= 2026-03-02 отбрасывается сразу после чтения (отложенная выборка не читается).
База — ряды гибрида + K1 `data/regen/gl3v/T4/T4K1H{h}.K1.dev_h{h}.parquet` (только t⁺ <= 2021-12-31). Бары — только < 2022-01-01
(`t4c5.px.bars_all(t, "dev")`). Ничего не пишет в реестр и ряды; кэш баров — в каталоге `CAL_CACHE` (по умолчанию — временный).
"""
from __future__ import annotations

import hashlib
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))

from models_v2 import daily as DL  # noqa: E402
from models_v2.gl3v.common import data as D  # noqa: E402
from models_v2.gl3v.t4c5 import px  # noqa: E402

DEV_END = pd.Timestamp("2021-12-31")
READ_END = pd.Timestamp("2026-03-02")
OUT = Path(__file__).resolve().parents[1]
T4 = ROOT / "data/regen/gl3v/T4"
CAL = ROOT / "data/calendar"
EVENTS = ROOT / "data/events.csv"
HS = (1, 5, 22)
EXPECT_K1 = {1: 0.23243, 5: 0.33742, 22: 0.47556}


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def base_path(h: int) -> Path:
    return T4 / f"T4K1H{h}.K1.dev_h{h}.parquet"


@lru_cache(maxsize=3)
def base(h: int) -> pd.DataFrame:
    """Гибрид + K1 на dev: date, ticker, tp, y, lnf (ln F гибрида + K1), lb0 (ln F гибрида), g2; t⁺ <= 2021-12-31."""
    d = pd.read_parquet(base_path(h), columns=["date", "ticker", "tp", "y", "lnf", "lb0", "g2"])
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    if d["tp"].max() > DEV_END or d["date"].max() > DEV_END:
        raise RuntimeError(f"h{h}: строки за границей dev")
    return d.sort_values(["ticker", "date"]).reset_index(drop=True)


def m17(fr: pd.DataFrame, lnf, mask=None) -> float:
    """М17 dev: среднее по 17 бумагам средней QLIKE бумаги (годы 2017–2021 по дате строки); mask — вклад строк mask (прочие = 0)."""
    y = fr["y"].to_numpy(float)
    r = y / np.exp(np.asarray(lnf, float))
    q = r - np.log(r) - 1.0
    yr = fr["date"].dt.year.to_numpy()
    q = np.where((yr >= 2017) & (yr <= 2021), q, np.nan)
    if mask is not None:
        q = np.where(mask, q, np.where(np.isnan(q), np.nan, 0.0))
    s = pd.Series(q).groupby(fr["ticker"].to_numpy()).mean()
    if len(s) != 17:
        raise RuntimeError(f"бумаг {len(s)}")
    return float(s.mean())


@lru_cache(maxsize=1)
def sessions() -> np.ndarray:
    """Общий календарь сессий dev: объединение дат и t⁺ ряда h1 (как `t4k1.inp.calendar`)."""
    b = base(1)
    return np.unique(np.concatenate([b["date"].to_numpy("datetime64[ns]"), b["tp"].to_numpy("datetime64[ns]")]))


def prev_session(t: np.ndarray) -> np.ndarray:
    """Предыдущая сессия общего календаря для каждой даты t (t — сессия); для первой — NaT."""
    s = sessions()
    i = np.searchsorted(s, t)
    out = np.full(len(t), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = i > 0
    out[ok] = s[i[ok] - 1]
    return out


def next_session(t: np.ndarray) -> np.ndarray:
    s = sessions()
    i = np.searchsorted(s, t, side="right")
    out = np.full(len(t), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = i < len(s)
    out[ok] = s[i[ok]]
    return out


def shift_sessions(t: np.ndarray, j: int) -> np.ndarray:
    """Сессия общего календаря на j позиций раньше (j > 0) даты t; за краем — NaT, без переноса."""
    s = sessions()
    i = np.searchsorted(s, t) - j
    out = np.full(len(t), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = (i >= 0) & (i < len(s))
    out[ok] = s[i[ok]]
    return out


def first_session_on_or_after(dates: np.ndarray, strict: bool = False) -> np.ndarray:
    s = sessions()
    i = np.searchsorted(s, dates, side="right" if strict else "left")
    out = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = i < len(s)
    out[ok] = s[i[ok]]
    return out


def _cut(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        df = df[df[c].isna() | (df[c] < READ_END)]
    return df.reset_index(drop=True)


@lru_cache(maxsize=1)
def exchange_days() -> pd.Series:
    d = pd.to_datetime(pd.read_csv(CAL / "torgovye_dni_moex.csv")["date"])
    return d[d < READ_END].reset_index(drop=True)


def cal_file(name: str) -> pd.DataFrame:
    """data/calendar/<name>.csv с датами (date, known_from, known_to) и отсечкой чтения."""
    df = pd.read_csv(CAL / f"{name}.csv")
    for c in ("date", "known_from", "known_to"):
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return _cut(df, ["date"])


@lru_cache(maxsize=1)
def events() -> pd.DataFrame:
    e = pd.read_csv(EVENTS)
    e = e[e["tip"] != "tip"]
    e["ann"] = pd.to_datetime(e["data_obyavleniya"], errors="coerce")
    e["date"] = pd.to_datetime(e["data_sobytiya"], errors="coerce")
    return _cut(e, ["date"])


# ---------- события: таблица (ticker | '*', date, known_from, known_to) ----------

def ev_table(kind: str) -> pd.DataFrame:
    """Событие → (ticker, date, known_from, known_to); ticker '*' — для всех бумаг. Дата события — дата календаря (не сессия)."""
    e = events()
    if kind == "EXPI":       # квартальная экспирация индексных фьючерсов (MIX/RTS), даты ISS `events.csv` (IMOEX), PIT — data_obyavleniya
        x = e[(e["tip"] == "forts_expiraciya") & (e["ticker"] == "IMOEX")]
        return pd.DataFrame({"ticker": "*", "date": x["date"], "known_from": x["ann"], "known_to": pd.NaT})
    if kind == "EXPI_CAL":   # то же по `data/calendar/expirations.csv` (known_from / known_to, № 94)
        c = cal_file("expirations")
        return pd.DataFrame({"ticker": "*", "date": c["date"], "known_from": c["known_from"], "known_to": c["known_to"]})
    if kind == "EXPS":       # экспирация фьючерса на свою акцию
        x = e[(e["tip"] == "forts_expiraciya") & e["ticker"].isin(D.TICKERS)]
        return pd.DataFrame({"ticker": x["ticker"], "date": x["date"], "known_from": x["ann"], "known_to": pd.NaT})
    if kind == "REB":        # ребалансировка IMOEX: дата вступления в силу, PIT — дата объявления пересмотра
        x = e[e["tip"] == "imoex_peresmotr"]
        return pd.DataFrame({"ticker": "*", "date": x["date"], "known_from": x["ann"], "known_to": pd.NaT})
    if kind == "REBT":       # изменение веса / состава по своей бумаге (free float, включение, исключение)
        x = e[e["tip"].isin(["imoex_free_float", "imoex_vklyuchenie", "imoex_iskluchenie"]) & e["ticker"].isin(D.TICKERS)]
        return pd.DataFrame({"ticker": x["ticker"], "date": x["date"], "known_from": x["ann"], "known_to": pd.NaT})
    if kind == "CBR":        # плановые заседания ЦБ по ключевой ставке, known_from из календаря; внеплановые — known_from = дата
        c = cal_file("cbr")
        return pd.DataFrame({"ticker": "*", "date": c["date"], "known_from": c["known_from"], "known_to": pd.NaT})
    if kind == "FOMC":
        c = cal_file("fomc")
        return pd.DataFrame({"ticker": "*", "date": c["date"], "known_from": c["known_from"], "known_to": pd.NaT})
    if kind == "CPIUS":
        c = cal_file("cpi_us")
        return pd.DataFrame({"ticker": "*", "date": c["date"], "known_from": c["known_from"], "known_to": pd.NaT})
    raise ValueError(kind)


def mask_on(fr: pd.DataFrame, tab: pd.DataFrame, target: np.ndarray, pit: bool = True) -> np.ndarray:
    """Строка (d, бумага) помечена, если у бумаги (или '*') есть событие с датой сессии = target и (при pit) known_from <= d < known_to.

    `tab.sess` — сессия, на которую приходится событие (подставляется вызывающим)."""
    d = fr["date"].to_numpy("datetime64[ns]")
    tk = fr["ticker"].to_numpy()
    m = np.zeros(len(fr), bool)
    for r in tab.itertuples(index=False):
        if pd.isna(r.sess):
            continue
        hit = target == np.datetime64(r.sess)
        if r.ticker != "*":
            hit &= tk == r.ticker
        if pit:
            kf = np.datetime64(r.known_from) if pd.notna(r.known_from) else np.datetime64(r.sess)
            hit &= d >= kf
            if pd.notna(r.known_to):
                hit &= d < np.datetime64(r.known_to)
        m |= hit
    return m


def with_sess(tab: pd.DataFrame, after: bool = False) -> pd.DataFrame:
    """Сессия события: первая сессия >= даты (after — первая сессия > даты: событие после закрытия основной сессии)."""
    t = tab.copy()
    t["sess"] = first_session_on_or_after(t["date"].to_numpy("datetime64[ns]"), strict=after)
    return t


# ---------- бары: ночной член, число баров ----------

def _cache_dir() -> Path:
    p = Path(os.environ.get("CAL_CACHE", "/tmp/cal_cache_r8c"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def day_bars() -> pd.DataFrame:
    """По (бумага, дата) dev: r_on (ln open первого бара − ln close последнего бара прошлого дня), rv_all (Σr² с разрывом), n_all, n_main, first_hhmm, last_hhmm."""
    cp = _cache_dir() / "day_bars.parquet"
    if cp.exists():
        return pd.read_parquet(cp)
    out = []
    for t in D.TICKERS:
        b = px.bars_all(t, "dev")
        day = b["begin"].dt.normalize()
        first = (day != day.shift(1)).to_numpy()
        lc, lo = np.log(b["close"].to_numpy(float)), np.log(b["open"].to_numpy(float))
        prev = np.concatenate([[np.nan], lc[:-1]])
        r = np.where(first, lc - prev, np.diff(lc, prepend=np.nan))
        r = np.where(np.isnan(r), lc - lo, r)
        hm = b["begin"].dt.strftime("%H:%M")
        main = ((hm >= DL.T_FROM) & (hm <= DL.T_TO)).to_numpy()
        g = pd.DataFrame({"date": day.to_numpy(), "r2": r ** 2, "main": main, "hm": hm.to_numpy()})
        agg = g.groupby("date").agg(rv_all=("r2", "sum"), n_all=("r2", "size"), n_main=("main", "sum"), first_hhmm=("hm", "first"), last_hhmm=("hm", "last"))
        idx = np.flatnonzero(first)
        on = pd.DataFrame({"date": day.to_numpy()[idx], "r_on": lo[idx] - prev[idx]}).set_index("date")
        agg = agg.join(on).reset_index()
        agg.insert(0, "ticker", t)
        out.append(agg)
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(cp, index=False)
    return res
