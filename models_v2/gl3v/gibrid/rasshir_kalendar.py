"""Z04: сведения, известные заранее — календарь недели и выходных сессий, дивиденды (строгое и мягкое правило известности), заседания по ключевой ставке.

Строка панели — (ticker, date = d, tp = дата цели). Дивиденды: событие (дата гэпа `gap`) входит, если дата известности ≤ d и d < gap ≤ tp. Строгое правило — как K1s
(`t4k1s.events`): дата известности = max(announce_pit, реестр − 10 дней); мягкое — `announce_pit ≤ d`. g = ln(1 − ΣDPS / P_d), P_d — закрытие дня d; g² — слагаемое K1.
Заседания: плановое известно с `known_from`; внеплановое — с собственной даты (в окно цели (d, tp] впереди d не попадает). Календарь выходных сессий опубликован заранее
(дата публикации в репозитории не найдена — допущение). До 2025 года DSVD-сессий не было: файла-календаря нет, флаг 0 выведен из года (kal = 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import puti

CAL_VYH = puti.REPO / "docs/issledovaniya/2026-10-30_kalendar_moex_2025_2026.csv"
CBR = puti.REPO / "data/calendar/cbr.csv"
STOLBCY_DIV = ["okno", "gap_tp", "g", "g2"]
STOLBCY_CAL = ["dow_d", "dow_tp", "vyh_d", "vyh_tp", "kal_d", "kal_tp"]
STOLBCY_CBR = ["cbr_okno", "cbr_dni_do"]


def kalendar_vyh(path=CAL_VYH) -> pd.DataFrame:
    c = pd.read_csv(path, parse_dates=["date"])
    return pd.DataFrame({"date": c["date"], "vyh": (c["tip"] == "vyhodnaya_sessiya_DSVD").astype(int)})


def kalendar(p: pd.DataFrame, cal: pd.DataFrame | None = None) -> pd.DataFrame:
    """День недели (0 = пн … 6 = вс) и флаг сессии выходного дня (DSVD) по дате прогноза и по дате цели; kal = 1, если дата есть в календаре MOEX 2025–2026."""
    cal = kalendar_vyh() if cal is None else cal
    vy = cal.set_index("date")["vyh"]
    out = pd.DataFrame(index=p.index)
    for s, c in (("d", "date"), ("tp", "tp")):
        out[f"dow_{s}"] = p[c].dt.dayofweek.astype(float).where(p[c].notna())
        v = p[c].map(vy)
        out[f"kal_{s}"] = v.notna().astype(int)
        out[f"vyh_{s}"] = v.fillna(0).astype(int).where(p[c].notna())
    return out[STOLBCY_CAL]


def _dostupno(ev: pd.DataFrame) -> pd.Series:
    """Дата, с которой событие известно: столбец `announce_pit` (строгая: уже max с реестр − 10 дней; мягкая — как в своде)."""
    return ev["announce_pit"]


def dividendy(p: pd.DataFrame, ev: pd.DataFrame, close: pd.DataFrame, dostupno=_dostupno) -> pd.DataFrame:
    """okno, gap_tp, g, g2 по строкам `p` (индекс сохраняется). События `ev`: ticker, dps, announce_pit, gap."""
    f = p[["ticker", "date", "tp"]].assign(i=np.arange(len(p)))
    e = ev.assign(avail=dostupno(ev))
    m = f.merge(e[["ticker", "dps", "gap", "avail"]], on="ticker")
    m = m[(m["avail"] <= m["date"]) & (m["gap"] > m["date"]) & (m["gap"] <= m["tp"])]
    m = m.assign(e=(m["gap"] == m["tp"]).astype(int))
    s = m.groupby("i").agg(dps=("dps", "sum"), gap_tp=("e", "max"), ticker=("ticker", "first"), date=("date", "first"))
    s = s.reset_index().merge(close.rename(columns={"close": "pd"}), on=["ticker", "date"], how="left")
    x = s["dps"].to_numpy(float) / s["pd"].to_numpy(float)
    ok = np.isfinite(x) & (x > 0) & (x < 1)
    g = np.where(ok, np.log1p(-np.where(ok, x, 0.0)), np.nan)
    out = pd.DataFrame(0.0, index=np.arange(len(p)), columns=STOLBCY_DIV)
    i = s["i"].to_numpy(int)
    out.loc[i, "okno"], out.loc[i, "gap_tp"] = 1.0, s["gap_tp"].to_numpy(float)
    out.loc[i, "g"], out.loc[i, "g2"] = g, np.where(ok, g ** 2, 0.0)
    out.index = p.index
    return out


def zasedaniya(p: pd.DataFrame, cbr: pd.DataFrame, bez_known_from: bool = False) -> pd.DataFrame:
    """cbr_okno — известное на d заседание в (d, tp]; cbr_dni_do — календарных дней до ближайшего известного заседания после d (NaN, если такого нет)."""
    d, tp = p["date"].to_numpy("datetime64[ns]")[:, None], p["tp"].to_numpy("datetime64[ns]")[:, None]
    m = cbr["date"].to_numpy("datetime64[ns]")[None, :]
    kf = cbr["known_from"].to_numpy("datetime64[ns]")[None, :]
    known = np.ones((len(p), m.shape[1]), dtype=bool) if bez_known_from else (kf <= d)  # bez_known_from — только мутант для теста
    okno = (known & (m > d) & (m <= tp)).any(axis=1)
    dd = np.where(known & (m > d), (m - d) / np.timedelta64(1, "D"), np.inf).min(axis=1)
    return pd.DataFrame({"cbr_okno": okno.astype(float), "cbr_dni_do": np.where(np.isfinite(dd), dd, np.nan)}, index=p.index)


def cbr_chitat(path=CBR) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date", "known_from"])
