"""Лист В15-S0: проверки дат доступности по данным (календари публикаций проекта; строки позже 2021-12-31 отбрасываются при чтении) и семантики меток макро-рядов."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22g.frame import _read_csv_until
from models_v2.gl3v.lgbm_s0 import raw as RW

CAL = "data/calendar/"


def read_cal(root, name: str) -> pd.DataFrame:
    """Календарь проекта (`data/calendar/<name>.csv`) со строками date <= 2021-12-31."""
    return _read_csv_until(Path(root) / CAL / f"{name}.csv", RW.CUT, False, parse_dates=["date"])


def cpi_us(root, raw: RW.Raw) -> dict:
    """Релизы ИПЦ США (календарь BLS): число релизов, максимум дней от конца отчётного месяца до релиза, доля меток сырья, чья граница m30 не раньше релиза (граница безопасна), медиана «утечки» метки."""
    c = read_cal(root, "cpi_us")
    ref = pd.to_datetime(c["event"].str.extract(r"\((\w+ \d{4})\)")[0], format="%B %Y", errors="coerce")
    ok = ref.notna()
    lag = (c.loc[ok, "date"] - (ref[ok] + pd.offsets.MonthEnd(0))).dt.days
    r = raw.mraw["cpi_us"]
    rel = pd.Series(c.loc[ok, "date"].to_numpy(), index=ref[ok].to_numpy())
    rel_of = rel.reindex(pd.DatetimeIndex(r["date"].dt.to_period("M").dt.to_timestamp()))
    have = rel_of.notna().to_numpy()
    bound = (r["date"] + pd.offsets.MonthEnd(0) + pd.Timedelta(days=30)).to_numpy()[have]
    return {"релизов": int(ok.sum()), "макс. дней от конца месяца до релиза": int(lag.max()), "меток сырья со своим релизом": int(have.sum()),
            "граница m30 не раньше релиза, доля": float((bound >= rel_of.to_numpy()[have]).mean()),
            "медиана: релиз позже метки, дней": float(((rel_of.to_numpy()[have] - r["date"].to_numpy()[have]) / np.timedelta64(1, "D")).mean())}


def key_rate(root, raw: RW.Raw) -> dict:
    """Ставка ЦБ: для каждой метки, где значение меняется, есть заседание из календаря ЦБ в окне [метка − 10 дн; метка] (решение известно до даты вступления в силу)."""
    c = read_cal(root, "cbr")["date"].to_numpy()
    r = raw.mraw["key_rate_cbr"]
    ch = r[r["value"].diff().fillna(0) != 0]["date"].to_numpy()
    ok = [bool(((c <= x) & (c >= x - np.timedelta64(10, "D"))).any()) for x in ch]
    return {"изменений ставки в сырье": len(ch), "с заседанием в окне 10 дн до метки": int(sum(ok)), "доля": float(np.mean(ok)) if ok else float("nan")}


def labels(raw: RW.Raw) -> pd.DataFrame:
    """Семантика меток макро-рядов: число меток, доля на 1-е число месяца, доля на последний день месяца, доля на понедельник."""
    rows = []
    for k, r in raw.mraw.items():
        d = r["date"]
        rows.append({"ряд": k, "меток": len(d), "доля 1-е число": float((d.dt.day == 1).mean()), "доля последний день месяца": float(d.dt.is_month_end.mean()),
                     "доля понедельник": float((d.dt.weekday == 0).mean()), "первая": str(d.min().date()), "последняя": str(d.max().date())})
    return pd.DataFrame(rows)
