"""Т-004, Л19: данные движка CEL — бары D, H4, H1, дневной IMOEX, ставка разработки; режимы `razrabotka` и `vorota`.

Режим `razrabotka`: каждый ряд (бары, индекс, ставка) режется `дата <= 2021-12-30` ПРИ ЧТЕНИИ (фильтр pyarrow), затем проверяется охранником.
Режим `vorota`: до 2026-02-03; доступен только внутри `gate()`, которую открывает команда открытия (`cel_vorota`).
Данные позже 2026-02-27 не читаются никогда (жёсткая обрезка в обоих режимах).

Правила данных (записаны в CEL_KRUG1.md):
- H4 — блоки по 4 часовых бара ВНУТРИ дня по порядку баров; последний блок дня короче (при 9 часовых барах 10…18 — три блока: 4, 4, 1).
- IMOEX дневной — закрытие последней 10-минутной свечи дня; SMA 200 — по этим закрытиям (200 наблюдений, без заполнения).
- Фильтр: флаг +1 — закрытие дня выше SMA 200, −1 — ниже, 0 — SMA ещё не определена. Для D-бара — флаг этого же дня; для внутридневного —
  флаг последнего ЗАВЕРШЁННОГО дня (строго раньше). Для IMOEX — то же по датам индекса.
"""
from __future__ import annotations

import contextlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sharpe_pech_lib as L  # noqa: E402

ROOT = L.ROOT
DAILY = ROOT / "moex_volatility/results/final/strategies/data/ohlcv_daily_full.parquet"
HOURLY = ROOT / "moex_volatility/results/final/strategies/data/ohlcv_hourly_full.parquet"
IMOEX = ROOT / "moex_discovery/data/final_v6/candles_10m/external/IMOEX.parquet"
RATE_MACRO = L.KR_MACRO
TICKERS = list(L.TICKERS)
TFS = ("D", "H4", "H1")
LAST = {"razrabotka": pd.Timestamp("2021-12-30"), "vorota": pd.Timestamp("2026-02-03")}
HARD = pd.Timestamp("2026-02-27")
EVAL_START = pd.Timestamp("2015-01-05")
SMA_DAYS = 200
_GATE = {"open": False}


@contextlib.contextmanager
def gate():
    """Открывает режим `vorota` на время блока. Вызывается только из команды открытия (`cel_vorota`)."""
    _GATE["open"] = True
    try:
        yield
    finally:
        _GATE["open"] = False


def last_day(mode):
    if mode not in LAST:
        raise ValueError(f"режим {mode!r}: допустимы {list(LAST)}")
    if mode == "vorota" and not _GATE["open"]:
        raise PermissionError("режим vorota доступен только из команды открытия ворот")
    return min(LAST[mode], HARD)


def _cut_filter(col, last, is_str=False):
    """Фильтр pyarrow «значение за последний день включительно» — режет при чтении."""
    if is_str:
        return [(col, "<", (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))]
    return [(col, "<", last + pd.Timedelta(days=1))]


def _guard(series, last, what):
    """Охранник: бар позже последнего дня режима — ошибка, не молчаливая обрезка."""
    if len(series) and pd.Timestamp(series.max()) >= last + pd.Timedelta(days=1):
        raise RuntimeError(f"{what}: прочитан бар позже {last.date()} ({pd.Timestamp(series.max())})")


def read_bars(mode, daily=DAILY, hourly=HOURLY):
    last = last_day(mode)
    d = pd.read_parquet(daily, filters=_cut_filter("date", last))
    h = pd.read_parquet(hourly, filters=_cut_filter("datetime", last))
    _guard(d["date"], last, "дневные бары")
    _guard(h["datetime"], last, "часовые бары")
    d, h = d[d["ticker"].isin(TICKERS)], h[h["ticker"].isin(TICKERS)]
    return d.sort_values(["ticker", "date"]).reset_index(drop=True), h.sort_values(["ticker", "datetime"]).reset_index(drop=True)


def read_imoex(mode, path=IMOEX):
    """Дневное закрытие IMOEX: закрытие последней свечи дня. Столбец `begin` — строка, фильтр строковый."""
    last = last_day(mode)
    c = pd.read_parquet(path, columns=["begin", "close"], filters=_cut_filter("begin", last, is_str=True))
    b = pd.to_datetime(c["begin"])
    _guard(b, last, "IMOEX")
    c = c.assign(date=b.dt.normalize(), b=b).sort_values("b")
    return c.groupby("date")["close"].last().astype(float)


def read_rate(mode, path=RATE_MACRO):
    """Фактическая ключевая ставка для разработки: ряд `key_rate_cbr` (% → доля), покрывает 2013-09-13 … ; ряд владельца (fastbt/rates) начинается
    18.12.2017 и 2015–2017 не покрывает. Продлён на календарные дни вперёд, обрезан при чтении."""
    last = last_day(mode)
    k = pd.read_parquet(path, filters=_cut_filter("date", last))
    _guard(k["date"], last, "ставка")
    s = k.set_index(pd.to_datetime(k["date"]))["value"].sort_index().astype(float) / 100.0
    return s.reindex(pd.date_range(s.index[0], last, freq="D"), method="ffill")


def read_rate_vladelec(mode, path=L.KR_VLAD):
    """Ряд владельца (как `kr_fact`), обрезан при чтении; начинается 18.12.2017 — только для сверки на общих датах."""
    last = last_day(mode)
    k = pd.read_csv(path, comment="#")
    k = k[pd.to_datetime(k["data_vstupleniya"]) <= last]
    s = k.set_index(pd.to_datetime(k["data_vstupleniya"]))["stavka_pct"].sort_index().astype(float) / 100.0
    return s.reindex(pd.date_range(s.index[0], last, freq="D"), method="ffill")


def to_h4(h):
    """Часовые → четырёхчасовые: блоки по 4 бара внутри дня; последний блок дня короче."""
    h = h.sort_values(["ticker", "datetime"]).copy()
    day = h["datetime"].dt.normalize()
    k = h.groupby(["ticker", day]).cumcount() // 4
    g = h.groupby(["ticker", day, k], sort=True)
    out = g.agg(datetime=("datetime", "first"), open=("open", "first"), high=("high", "max"), low=("low", "min"),
                close=("close", "last"), volume=("volume", "sum"), n=("close", "size")).reset_index(level=[1, 2], drop=True).reset_index()
    return out.sort_values(["ticker", "datetime"]).reset_index(drop=True)


def day_flags(dates, close):
    """Флаг по дням: +1 закрытие выше SMA 200 (включая этот день), −1 ниже, 0 — SMA не определена (или равенство)."""
    c = pd.Series(np.asarray(close, float))
    sma = c.rolling(SMA_DAYS).mean().values
    f = np.sign(np.asarray(close, float) - sma)
    return np.where(np.isnan(sma), 0, f).astype(np.int8)


def asof_flag(ref_dates, ref_flags, bar_days, strict):
    """Флаг на дату бара: последний день ряда ≤ дня бара (strict=False, D-бары) либо строго раньше (внутридневные)."""
    side = "left" if strict else "right"
    i = np.searchsorted(ref_dates, bar_days, side=side) - 1
    out = np.zeros(len(bar_days), dtype=np.int8)
    ok = i >= 0
    out[ok] = ref_flags[i[ok]]
    return out


@dataclass
class Bars:
    """Бары одной бумаги одного таймфрейма; `didx` — номер дня бара среди дней бумаги; `cal` — индекс дня бумаги в календаре таймфрейма."""
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    day: np.ndarray
    didx: np.ndarray
    days: np.ndarray
    cal: np.ndarray
    fown: np.ndarray
    fmkt: np.ndarray


@dataclass
class Market:
    mode: str
    last: pd.Timestamp
    bars: dict
    cal: dict
    rate: pd.Series | None = None


def _bars_of(g, tcol, dflag_dates, dflag, mflag_dates, mflag, daily_tf):
    day = g[tcol].values.astype("datetime64[D]")
    days, didx = np.unique(day, return_inverse=True)
    strict = not daily_tf
    return Bars(o=g["open"].values.astype(float), h=g["high"].values.astype(float), l=g["low"].values.astype(float), c=g["close"].values.astype(float),
                day=day, didx=didx.astype(np.int64), days=days, cal=np.zeros(0, np.int64),
                fown=asof_flag(dflag_dates, dflag, day, strict), fmkt=asof_flag(mflag_dates, mflag, day, strict))


def build_market(d, h, idx_close, mode="razrabotka", last=None, rate=None):
    """Рынок из таблиц (чистая функция; настоящий загрузчик — `load_market`, тесты подают синтетику)."""
    last = last if last is not None else LAST[mode]
    d, h = d.sort_values(["ticker", "date"]).reset_index(drop=True), h.sort_values(["ticker", "datetime"]).reset_index(drop=True)
    mdates = idx_close.index.values.astype("datetime64[D]")
    mflag = day_flags(mdates, idx_close.values)
    h4 = to_h4(h)
    src = {"D": (d, "date"), "H4": (h4, "datetime"), "H1": (h, "datetime")}
    bars = {tf: {} for tf in TFS}
    for t in sorted(d["ticker"].unique()):
        dd = d[d["ticker"] == t]
        ddates = dd["date"].values.astype("datetime64[D]")
        dflag = day_flags(ddates, dd["close"].values)
        for tf in TFS:
            df, tcol = src[tf]
            g = df[df["ticker"] == t]
            if len(g):
                bars[tf][t] = _bars_of(g, tcol, ddates, dflag, mdates, mflag, tf == "D")
    cal = {tf: np.unique(np.concatenate([b.days for b in bars[tf].values()])) for tf in TFS}
    for tf in TFS:
        for b in bars[tf].values():
            b.cal = np.searchsorted(cal[tf], b.days)
    return Market(mode=mode, last=last, bars=bars, cal=cal, rate=rate)


def load_market(mode="razrabotka", daily=DAILY, hourly=HOURLY, imoex=IMOEX, rate=RATE_MACRO):
    d, h = read_bars(mode, daily, hourly)
    return build_market(d, h, read_imoex(mode, imoex), mode, last_day(mode), read_rate(mode, rate))


def consistency(d, h):
    """Дневное закрытие против последнего часового закрытия дня: доля совпадений (|Δ| ≤ 1e-6), дни только в одном ряду, худшие расхождения."""
    hl = h.assign(date=h["datetime"].dt.normalize()).sort_values("datetime").groupby(["ticker", "date"], as_index=False)["close"].last()
    j = d[["ticker", "date", "close"]].merge(hl, on=["ticker", "date"], how="outer", suffixes=("_d", "_h"), indicator=True)
    both = j[j["_merge"] == "both"]
    diff = (both["close_d"] - both["close_h"]).abs()
    worst = both.assign(diff=diff).nlargest(3, "diff")[["ticker", "date", "close_d", "close_h", "diff"]]
    rel = diff / both["close_d"]
    by_year = {int(y): float((diff[both["date"].dt.year == y] <= 1e-6).mean()) for y in sorted(both["date"].dt.year.unique())}
    return {"both": len(both), "share_same": float((diff <= 1e-6).mean()), "only_daily": int((j["_merge"] == "left_only").sum()),
            "only_hourly": int((j["_merge"] == "right_only").sum()), "worst": worst, "by_year": by_year,
            "rel_p95": float(rel.quantile(0.95)), "rel_p99": float(rel.quantile(0.99)), "rel_max": float(rel.max()), "n_over_1pct": int((rel > 0.01).sum())}


def rate_check(macro, vladelec):
    """Ряд для разработки против ряда владельца на общих датах: max |Δ| (доли годовых)."""
    j = pd.concat([macro.rename("m"), vladelec.rename("v")], axis=1, join="inner")
    return float((j["m"] - j["v"]).abs().max()) if len(j) else float("nan")
