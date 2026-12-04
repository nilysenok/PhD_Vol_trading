"""Независимая реализация слоя K1 (H22-16 / H22-18) по тексту карточек и K1_CARD разд. 2. Без импорта lgbm_h22k, t4k1, t4c5, diag.
Только dev: свод — потоковое чтение с отсечкой record_date ≥ 2022-01-01 (значения поздних строк не сохраняются); бары — begin < 2022-01-01; календарь — date ≤ 2021-12-31."""
from __future__ import annotations

import csv
import glob
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22C")
import h22c_own as C  # noqa: E402

O = C.O
R = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v/"
LGB = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/"
SCR = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h22k/"
DEVEND = "2021-12-31"  # включительно
AGR = {"dohod.ru", "investmint.ru", "investfuture.ru", "smart-lab.ru"}
H = 22


def _hosts(u):
    return {h.lower().removeprefix("www.") for h in re.findall(r"https?://([^/\s;)]+)", u or "")}


def read_svod(path=R + "docs/issledovaniya/div_sverka_svod.csv", only_godna_korr=True):
    """Свод: потоково, строки с record_date > 2021-12-31 не сохраняются."""
    out = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if not r["record_date"] or r["record_date"] > DEVEND:
                continue
            out.append(r)
    e = pd.DataFrame(out)
    for c in ("record_date", "announce_pit"):
        e[c] = pd.to_datetime(e[c].replace("", None))
    e["dps"] = pd.to_numeric(e["dps_rub"])
    e["godna_korr"] = e["godna_korr"].astype(int)
    return e


def read_sverka():
    """Строки файлов сверки (круг 2 перекрывает круг 1 по ключу тикер/реестр/таблица); только реестр ≤ 2021-12-31."""
    files = sorted((p for p in glob.glob(R + "docs/issledovaniya/*div_sverka*_*.csv") if not p.endswith("svod.csv")), key=lambda p: ("sverka2" in p, p))
    by = {}
    for p in files:
        with open(p, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["record_date"] and r["record_date"] <= DEVEND and r["src_tablica"] == "2017_2021":
                    r["_file"] = os.path.basename(p)
                    by[(r["ticker"], r["record_date"])] = r
    return by


def agg_only(sv):
    """Второй источник — только агрегаторы: тип не первичный и все хосты ⊆ агрегаторы (хосты есть)."""
    s = set()
    for (t, rd), r in sv.items():
        tip, h = r.get("tip_istochnika") or "", _hosts(r.get("source2_url"))
        if not (tip.startswith("pervichnoe") or "emitent" in tip) and h and h <= AGR:
            s.add((t, rd))
    return s


def events(strict=True, with_unfit=False):
    """События слоя по правилу: godna_korr=1, DPS>0, announce_pit есть; строгий набор — без «только агрегаторы»; VTBR × 5000 (консолидация 2024-07-15)."""
    e = read_svod()
    sv = read_sverka()
    drop = agg_only(sv)
    e["agg"] = [(t, d.strftime("%Y-%m-%d")) in drop for t, d in zip(e["ticker"], e["record_date"])]
    ok = (e["godna_korr"] == 1) & (e["dps"] > 0) & e["announce_pit"].notna()
    if strict:
        ok &= ~e["agg"]
    out = e[ok].copy().reset_index(drop=True)
    out["dps_b"] = np.where(out["ticker"] == "VTBR", out["dps"] * 5000.0, out["dps"])
    return (out, e) if with_unfit else out


def gap_session(cal: np.ndarray, rd: pd.Timestamp):
    """Первая сессия без дивиденда, режим T+2 (на dev): s0 = последняя сессия ≤ даты реестра (расчёты по s0 попадают в реестр), последний день с дивидендом = s0 − 2 сессии,
    первый день без дивиденда = s0 − 1 сессия. (Моя первая версия брала сессию строго до реестра — ошибка для реестра на выходной; найдена сверкой с автором.)"""
    i = int(np.searchsorted(cal, rd.to_datetime64(), side="right")) - 2
    return pd.Timestamp(cal[i]) if i >= 0 else pd.NaT


def with_gap(ev, cal):
    ev = ev.copy()
    ev["gap"] = [gap_session(cal, r) for r in ev["record_date"]]
    return ev


def read_days():
    d = pd.read_csv(R + "data/calendar/torgovye_dni_moex.csv", parse_dates=["date"])
    return d[d["date"] <= DEVEND].sort_values("date")["date"].reset_index(drop=True)


def cal_target(days: pd.Series, dates_u) -> dict:
    """t⁺ = d + 22 сессии по календарю, видимому на d (год дня торгов виден с 1 января его года); нет — NaT."""
    dv = days.to_numpy("datetime64[ns]")
    yr = days.dt.year.to_numpy()
    out = {}
    for d in pd.DatetimeIndex(dates_u):
        vis = dv[yr <= d.year]
        i = int(np.searchsorted(vis, d.to_datetime64()))
        ok = i < len(vis) and vis[i] == d.to_datetime64() and i + H < len(vis)
        out[d] = pd.Timestamp(vis[i + H]) if ok else pd.NaT
    return out


def bars():
    """Закрытие и открытие основной сессии (бары 10:00…18:40) по дням; кэш в scratch."""
    f = SCR + "oc.parquet"
    if os.path.exists(f):
        return pd.read_parquet(f)
    out = []
    for t in O.TICK:
        b = ds.dataset(R + f"data/iss_check/bars_10m_full/{t}.parquet").to_table(
            columns=["begin", "open", "close"], filter=ds.field("begin") < pd.Timestamp("2022-01-01").to_pydatetime()).to_pandas().sort_values("begin")
        assert b["begin"].max() < pd.Timestamp("2022-01-01")
        tt = b["begin"].dt.strftime("%H:%M")
        m = b[(tt >= "10:00") & (tt <= "18:40")]
        day = m["begin"].dt.normalize()
        g = m.groupby(day)
        ev_ = b[tt > "18:40"]
        eg = ev_.groupby(ev_["begin"].dt.normalize())
        x = pd.DataFrame({"open": g["open"].first(), "close": g["close"].last()})
        x["ev_open"], x["ev_close"] = eg["open"].first(), eg["close"].last()
        x["ticker"] = t
        out.append(x.rename_axis("date").reset_index())
    r = pd.concat(out, ignore_index=True)
    os.makedirs(SCR, exist_ok=True)
    r.to_parquet(f)
    return r


def g2_rows(D, tpc, ev, px, ann=None, gapcol="gap"):
    """g² по строкам D (date, ticker): событие бумаги с датой гэпа = t⁺(строки, календарь на d), announce ≤ d; g = ln(1 − ΣDPS/P_d); P_d — закрытие дня d. Возвращает g2, число событий в строке."""
    ann = ev["announce_pit"] if ann is None else ann
    key = {}
    for t, g, a, x in zip(ev["ticker"], ev[gapcol], ann, ev["dps_b"]):
        key.setdefault((t, g), []).append((a, x))
    P = px.set_index(["ticker", "date"])["close"]
    g2 = np.zeros(len(D))
    nev = np.zeros(len(D), int)
    for i, (d, t, tp) in enumerate(zip(D["date"], D["ticker"], D["tp_cal"])):
        if pd.isna(tp) or (t, tp) not in key:
            continue
        use = [x for a, x in key[(t, tp)] if a <= d]
        if not use:
            continue
        p = P.get((t, d), np.nan)
        if not np.isfinite(p) or sum(use) / p >= 1:
            continue
        g2[i] = np.log(1 - sum(use) / p) ** 2
        nev[i] = len(use)
    return g2, nev


def layer(f, g2):
    return np.where(g2 > 0, f + g2, f)


def setup():
    """Кадр D (own.pkl: date, ticker, rv, f, tp панели), календарь целей, сессии панели, бары."""
    S = pickle.load(open(SCR.replace("prov_h22k", "prov_h22c") + "own.pkl", "rb"))
    D = S["D"].copy()
    days = read_days()
    tc = cal_target(days, np.sort(D["date"].unique()))
    D["tp_cal"] = D["date"].map(tc)
    P = O.read_panel()
    return S, D, days, np.sort(P["date"].unique()), bars()
