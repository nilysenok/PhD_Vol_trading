"""Независимый календарь торговых дней «как известно на день d» (проверка В11-PROV-K).
Строится сам из: kalendar_fakty.csv (факты), файла дней торгов проекта (data/calendar/torgovye_dni_moex.csv), дат панели (умолчание ❓) и правила из KALENDAR_PIT.md.
Без импорта lgbm_h22*, t4k1, t4c5 и без чтения kalendar_pit.csv автора (его читает только km_cal_check.py — для сверки). Все входы с предикатом date < 2026-03-02."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

LIM = pd.Timestamp("2026-03-02")
R = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v/"
FACTS = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/kalendar/kalendar_fakty.csv"
PANEL = R + "moex_volatility/data/features/features_all.parquet"
PROJ_END = pd.Timestamp("2024-12-30")
START = pd.Timestamp("2014-08-26")
H = 22


def read_facts():
    out = []
    with open(FACTS, encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for r in rd:
            if r and pd.Timestamp(r[0]) < LIM:
                out.append(dict(date=pd.Timestamp(r[0]), trading=(r[1] == "да"), typ=r[2], kf=pd.Timestamp(r[3])))
    return out


def read_proj():
    out = set()
    with open(R + "data/calendar/torgovye_dni_moex.csv", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for r in rd:
            if r and pd.Timestamp(r[0]) < LIM:
                out.add(pd.Timestamp(r[0]))
    return out


def read_panel_dates():
    t = ds.dataset(PANEL).to_table(columns=["date"], filter=ds.field("date") < LIM.to_pydatetime()).to_pandas()
    u = pd.DatetimeIndex(pd.to_datetime(t["date"]).unique()).sort_values()
    assert u.max() < LIM
    return u


def pub(y, facts):
    """Известность года y: min(1 января; самая ранняя known_from фактов года y)."""
    k = [f["kf"] for f in facts if f["date"].year == y]
    return min([pd.Timestamp(y, 1, 1)] + k)


def stop_only_days(facts):
    """Будни, у которых в фактах только строки «остановка» (в файле проекта их нет из-за остановки 2022; в базе — плановые торговые)."""
    s = {}
    for f in facts:
        s[f["date"]] = s.get(f["date"], True) and f["typ"] == "остановка"
    return s


def build_events(facts, proj, panel_dates=None, only_stop=None):
    """Версии дней: (known_from, ранг, порядок, день, торговый). Ранг: база 0, факт 1, умолчание «как в панели» 2 (при равной known_from позже — сильнее).
    only_stop — перечень дней-заплаток базы (по умолчанию из переданных фактов; тест усечения передаёт перечень полных фактов: это починка файла, не версия)."""
    ev, seq = [], 0
    if only_stop is None:
        only_stop = stop_only_days(facts)
    pubs = {y: pub(y, facts) for y in range(START.year, LIM.year + 1)}
    for x in pd.date_range(START, LIM - pd.Timedelta(days=1)):
        if x <= PROJ_END:
            tr = x in proj or (x.dayofweek < 5 and only_stop.get(x, False))
        else:
            tr = x.dayofweek < 5
        ev.append((pubs[x.year], 0, seq, x, tr))
        seq += 1
    for f in facts:
        ev.append((f["kf"], 1, seq, f["date"], f["trading"]))
        seq += 1
    ev = sorted(ev, key=lambda e: e[:3])
    if panel_dates is not None:
        end = {}
        for _, _, _, x, tr in ev:
            end[x] = tr
        pset = set(panel_dates)
        last = panel_dates.max()
        for x, tr in end.items():
            if x <= last and tr != (x in pset):
                ev.append((x, 2, seq, x, x in pset))
                seq += 1
        ev = sorted(ev, key=lambda e: e[:3])
    return ev


class Cal:
    def __init__(self, ev):
        self.ev = ev
        self.kf = np.array([e[0] for e in ev], dtype="datetime64[ns]")

    def state_at(self, d):
        """{день: торговый} на дату d: последняя версия дня с known_from ≤ d."""
        n = int(np.searchsorted(self.kf, np.datetime64(d), side="right"))
        st = {}
        for _, _, _, x, tr in self.ev[:n]:
            st[x] = tr
        return st

    def vis_at(self, d):
        st = self.state_at(d)
        return np.array(sorted(x for x, tr in st.items() if tr), dtype="datetime64[ns]")

    def sweep(self, dates):
        """Итератор (d, vis) по возрастающим датам; vis — отсортированные торговые дни, видимые на d."""
        st, k = {}, 0
        vis = None
        for d in dates:
            n = int(np.searchsorted(self.kf, np.datetime64(d), side="right"))
            if n != k or vis is None:
                for _, _, _, x, tr in self.ev[k:n]:
                    st[x] = tr
                k = n
                vis = np.array(sorted(x for x, tr in st.items() if tr), dtype="datetime64[ns]")
            yield d, vis


def target_of(d, vis, h=H):
    """t⁺ = d + h торговых дней календаря, видимого на d; d вне календаря или календарь не достаёт — NaT."""
    d64 = np.datetime64(d, "ns")
    i = int(np.searchsorted(vis, d64))
    if i < len(vis) and vis[i] == d64 and i + h < len(vis):
        return vis[i + h]
    return np.datetime64("NaT", "ns")


def targets(cal, dates, h=H):
    out = []
    for d, vis in cal.sweep(dates):
        out.append(target_of(d, vis, h))
    return np.array(out, dtype="datetime64[ns]")


def default_cal(with_default=True):
    facts, proj = read_facts(), read_proj()
    pdts = read_panel_dates() if with_default else None
    return Cal(build_events(facts, proj, pdts)), facts, proj, pdts
