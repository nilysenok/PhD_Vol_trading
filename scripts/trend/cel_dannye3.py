"""Т-004, Л21: данные круга 3 — дневные бары, собранные из часовых (10…18), и рынок на них.

Дневной бар из часовых: open — первого часового бара дня, high / low — максимум / минимум, close — последнего часового бара дня, объём — сумма. День бара — календарный день
его начала; вечерние торги в часовых рядах нет (последний бар — 18:00), поэтому дневное закрытие = закрытие 18:00. Режимы и обрезка — как в `cel_dannye`: разработка ≤ 30.12.2021
режется при чтении (фильтр pyarrow) и проверяется охранником; ворота — только внутри `D.gate()`; позже 2026-02-27 не читается никогда.
Рынок круга 3 — `D.build_market` с дневными барами «из часовых» вместо дневного файла: ключ `D` указывает на них, поэтому SMA-фильтры «своего тренда», отбор бумаг (126 сессий),
уровни дней (семейство F) и календарь месяцев считаются по ним. Индекс IMOEX и ставка — как в круге 1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402

HOURS = (10, 18)


def session_day(dt):
    """День, к которому относится часовой бар (его календарная дата)."""
    return dt.dt.normalize()


def daily_from_hourly(h):
    """Часовые бары (ticker, datetime, open, high, low, close, volume) → дневные (ticker, date, open, high, low, close, volume); только часы 10…18."""
    h = h[h["datetime"].dt.hour.between(*HOURS)].sort_values(["ticker", "datetime"])
    g = h.assign(date=session_day(h["datetime"])).groupby(["ticker", "date"], sort=True)
    out = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")).reset_index()
    return out[["ticker", "date", "open", "high", "low", "close", "volume"]]


def read_hourly(mode, hourly=D.HOURLY):
    """Часовые бары режима, обрезка при чтении (дневной файл круг 3 не читает)."""
    last = D.last_day(mode)
    h = pd.read_parquet(hourly, filters=D._cut_filter("datetime", last))
    D._guard(h["datetime"], last, "часовые бары")
    h = h[h["ticker"].isin(D.TICKERS)]
    return h.sort_values(["ticker", "datetime"]).reset_index(drop=True)


def build_market3(h, idx_close, mode="razrabotka", last=None, rate=None):
    """Рынок круга 3 из часовых баров (чистая функция; тесты подают синтетику)."""
    return D.build_market(daily_from_hourly(h), h, idx_close, mode, last, rate)


def load_market3(mode="razrabotka", hourly=D.HOURLY, imoex=D.IMOEX, rate=D.RATE_MACRO):
    h = read_hourly(mode, hourly)
    return build_market3(h, D.read_imoex(mode, imoex), mode, D.last_day(mode), D.read_rate(mode, rate))


def consistency3(d_old, h):
    """Сверка: дневные бары из часовых против дневного файла (закрытие и открытие), для текста документа. d_old — дневной файл (тот же срез)."""
    d3 = daily_from_hourly(h)
    j = d_old[["ticker", "date", "open", "close"]].merge(d3[["ticker", "date", "open", "close"]], on=["ticker", "date"], how="outer", suffixes=("_d", "_h"), indicator=True)
    b = j[j["_merge"] == "both"]
    rc = ((b["close_d"] - b["close_h"]).abs() / b["close_d"])
    ro = ((b["open_d"] - b["open_h"]).abs() / b["open_d"])
    yr = b["date"].dt.year
    return {"days_h": len(d3), "days_d": len(d_old), "both": len(b), "only_hourly": int((j["_merge"] == "right_only").sum()), "only_daily": int((j["_merge"] == "left_only").sum()),
            "close_same": float((rc <= 1e-9).mean()), "close_rel_p99": float(rc.quantile(0.99)), "open_same": float((ro <= 1e-9).mean()),
            "by_year": {int(y): {"close_same": float((rc[yr == y] <= 1e-9).mean()), "open_same": float((ro[yr == y] <= 1e-9).mean())} for y in sorted(yr.unique())}}
