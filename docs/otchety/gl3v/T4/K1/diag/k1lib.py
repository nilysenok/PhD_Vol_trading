"""Р8-K1 (архитектор), общие загрузчики диагностики: события свода Д8, календарь, ночной разрыв, ряды dev.

Только данные репозитория (толкование (131)). Свод читается с отсечкой record_date < 2026-03-02 (отложенная выборка не читается).
Бары — только dev (< 2022-01-01, `px.bars_all(t, "dev")`). Ряды моделей — версии манифестов FIX_h{1,5,22}.json (exact) и ряд
гибрида манифеста; в диагностику идут только строки t⁺ ≤ 2021-12-31. В реестр и ряды ничего не пишется.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))

from models_v2.gl3v.common import data as D, evalq  # noqa: E402
from models_v2.gl3v.stat import series as SS  # noqa: E402
from models_v2.gl3v.t4c5 import events as EV, px  # noqa: E402

DEV_END = pd.Timestamp("2021-12-31")
SVOD_READ_END = pd.Timestamp("2026-03-02")  # строки свода с реестром ≥ этой даты не читаются
OUT = Path(__file__).resolve().parents[1]
HS = (1, 5, 22)


def svod_all() -> pd.DataFrame:
    s = pd.read_csv(EV.SVOD, parse_dates=["record_date", "announce_pit"])
    return s[s["record_date"] < SVOD_READ_END].reset_index(drop=True)


def events_usable() -> pd.DataFrame:
    """Годные события как в `t4c5.events.load_svod` (godna_korr = 1, dps > 0, announce_pit есть), с отсечкой чтения."""
    ev = EV.load_svod()
    return ev[ev["record_date"] < SVOD_READ_END].reset_index(drop=True)


@lru_cache(maxsize=1)
def panel() -> pd.DataFrame:
    return D.load("dev")


@lru_cache(maxsize=3)
def pairs(h: int) -> pd.DataFrame:
    p = D.pairs(panel(), h)
    return p[["date", "ticker", "tp", "y"]].reset_index(drop=True)


def calendar() -> np.ndarray:
    p = pairs(1)
    return np.unique(np.concatenate([p["date"].to_numpy("datetime64[ns]"), p["tp"].to_numpy("datetime64[ns]")]))


def events_dev() -> pd.DataFrame:
    ev = EV.with_gap(events_usable(), calendar())
    return ev[ev["gap"] <= DEV_END].reset_index(drop=True)


def cal_by_ticker() -> dict:
    p = panel()
    return {t: np.sort(g["date"].to_numpy("datetime64[ns]")) for t, g in p.groupby("ticker")}


@lru_cache(maxsize=1)
def closes() -> pd.DataFrame:
    return px.closes("dev", list(D.TICKERS))


@lru_cache(maxsize=1)
def overnight() -> pd.DataFrame:
    """По (бумага, дата) dev: r_on = ln(open первого бара) − ln(close последнего бара прошлого дня); r_fc — то же до close первого бара."""
    out = []
    for t in D.TICKERS:
        b = px.bars_all(t, "dev")
        day = b["begin"].dt.normalize()
        first = (day != day.shift(1)).to_numpy()
        lc, lo = np.log(b["close"].to_numpy(float)), np.log(b["open"].to_numpy(float))
        prev = np.concatenate([[np.nan], lc[:-1]])
        idx = np.flatnonzero(first)
        out.append(pd.DataFrame({"ticker": t, "date": day.to_numpy()[idx], "r_on": lo[idx] - prev[idx], "r_fc": lc[idx] - prev[idx]}))
    return pd.concat(out, ignore_index=True)


def manifest(h: int) -> dict:
    return json.loads((ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text())


def exact_models(h: int) -> list:
    return [(v["model"], v["series_id"], v["kl"]) for v in manifest(h)["versions"] if v["role"] == "exact"]


def model_frames(h: int, series_id: str, kl: str) -> list:
    """Кадры версии по зёрнам (date, ticker, rv, f, tp) на строках t⁺ ≤ 2021-12-31; цель сверяется с панелью."""
    v = SS.find_version(h, series_id, kl)
    P = pairs(h)
    out = []
    for f in SS.version_frames(v, "dev"):
        f = f.copy()
        f["date"] = pd.to_datetime(f["date"])
        m = f.merge(P, on=["date", "ticker"], how="inner", validate="one_to_one")
        m = m[m["tp"] <= DEV_END]
        if not np.allclose(m["rv"].to_numpy(float), m["y"].to_numpy(float), rtol=1e-9, atol=0):
            raise RuntimeError(f"{series_id} h{h}: цель ряда ≠ цели панели")
        out.append(m[["date", "ticker", "tp", "rv", "f"]].reset_index(drop=True))
    return out


def hybrid_frames(h: int) -> dict:
    """Гибрид манифеста (F) и его база B0 (lb0) на строках t⁺ ≤ 2021-12-31."""
    fr = manifest(h)["hybrid"]["frame"]
    d = pd.read_parquet(ROOT / fr["file"], columns=["date", "ticker", "tp", "y", "lnf", "lb0"])
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    d = d[d["tp"] <= DEV_END].reset_index(drop=True)
    base = d[["date", "ticker", "tp"]].assign(rv=d["y"].to_numpy(float))
    return {"Гибрид": [base.assign(f=np.exp(d["lnf"].to_numpy(float)))], "Гибрид B0": [base.assign(f=np.exp(d["lb0"].to_numpy(float)))]}


def all_series(h: int) -> dict:
    s = {f"{m} {sid}" + ("" if kl == "KL0" else f" {kl}"): model_frames(h, sid, kl) for m, sid, kl in exact_models(h) if m in ("HAR-J", "XGBoost", "LightGBM", "HAR-C")}
    s.update(hybrid_frames(h))
    return s


def m17_of(fr: pd.DataFrame, loss: np.ndarray, mask: np.ndarray | None = None) -> float:
    """М17 dev (годы 2017–2021 по дате строки, как `t4c2.rule`): среднее по 17 бумагам среднего потерь бумаги; mask — обнуляет прочие строки (вклад)."""
    x = loss if mask is None else np.where(mask, loss, 0.0)
    s = pd.Series(x).groupby(fr["ticker"].to_numpy()).mean()
    if len(s) != 17:
        raise RuntimeError(f"бумаг {len(s)}")
    return float(s.mean())
