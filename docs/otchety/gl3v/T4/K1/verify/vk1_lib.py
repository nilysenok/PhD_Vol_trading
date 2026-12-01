"""Р8c-VK1: независимая библиотека проверяющего. Не импортирует `models_v2.gl3v.t4k1`, `t4c5`, `scripts.div_svod`, `fastbt` — только файлы данных.

События: свод Д8 (csv), файлы сверки (csv) — свой разбор; единицы VTBR по `data/corporate_actions.csv`; календарь — даты панели features_all; закрытие — последний бар 10:00…18:40 дня из M10.
Слой, М17, DM (STAT_CARD: Бартлетт, лаг h − 1 + ⌈4(T/100)^{2/9}⌉, HLN, Стьюдент T − 1), Холм, блочный бутстрап — своими формулами.
"""
from __future__ import annotations

import csv
import glob
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[6]
DOCS = ROOT / "docs/issledovaniya"
SVOD = DOCS / "div_sverka_svod.csv"
BARS = ROOT / "data/iss_check/bars_10m_full"
FEAT = ROOT / "moex_volatility/data/features/features_all.parquet"
CORP = ROOT / "data/corporate_actions.csv"
T4 = ROOT / "data/regen/gl3v/T4"
READ_END = pd.Timestamp("2026-03-02")
PANEL_END = {"dev": pd.Timestamp("2021-12-31"), "full": pd.Timestamp("2026-02-27")}
BAR_END = {"dev": pd.Timestamp("2022-01-01"), "full": pd.Timestamp("2026-01-01")}
T1_SWITCH = pd.Timestamp("2023-07-31")       # переход MOEX на T+1 (расчёты с 31.07.2023)
AGG = {"dohod.ru", "investmint.ru", "investfuture.ru", "smart-lab.ru"}
TICK = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")


# ---------- события ----------
def svod_events(read_end=READ_END) -> pd.DataFrame:
    rows = []
    with open(SVOD, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if not r["record_date"] or pd.Timestamp(r["record_date"]) >= read_end:
                continue
            try:
                dps = float(r["dps_rub"])
            except ValueError:
                continue
            if r["godna_korr"].strip() != "1" or not dps > 0 or not r["announce_pit"]:
                continue
            rows.append((r["ticker"], pd.Timestamp(r["record_date"]), dps, pd.Timestamp(r["announce_pit"])))
    return pd.DataFrame(rows, columns=["ticker", "record", "dps", "ann"])


def hosts(url: str) -> frozenset:
    return frozenset(h.lower().removeprefix("www.") for h in re.findall(r"https?://([^/\s;|)]+)", url or ""))


def sverka_rows(read_end=READ_END) -> pd.DataFrame:
    """Строки сверки; круг 2 (`sverka2`) перекрывает круг 1 по (бумага, реестр, таблица[, сумма для 2022+])."""
    files = sorted((p for p in glob.glob(str(DOCS / "*div_sverka*_*.csv")) if Path(p).name != SVOD.name), key=lambda p: ("sverka2" in Path(p).name, p))
    by = {}
    for p in files:
        with open(p, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if not r["record_date"] or pd.Timestamp(r["record_date"]) >= read_end:
                    continue
                try:
                    dps = float(r["dps_rub"])
                except ValueError:
                    dps = float("nan")
                wf = r["src_tablica"] != "2017_2021"
                by[(r["ticker"], r["record_date"], r["src_tablica"], dps if wf else None)] = dict(r, file=Path(p).name, dps=dps)
    out = pd.DataFrame(list(by.values()))
    out["record"] = pd.to_datetime(out["record_date"])
    out["hosts"] = out["source2_url"].map(hosts)
    out["tip"] = out["tip_istochnika"].fillna("")
    return out


def aggregator_only_keys(sv: pd.DataFrame) -> set:
    """Второй источник — только агрегаторы: хосты непусты и ⊆ AGG, тип источника не первичный."""
    out = set()
    for r in sv.itertuples(index=False):
        primary = "pervich" in r.tip or "emitent" in r.tip
        if r.hosts and r.hosts <= AGG and not primary:
            out.add((r.ticker, r.record, round(r.dps, 9)))
    return out


def split_factors() -> list:
    c = pd.read_csv(CORP)
    out = []
    for r in c.itertuples(index=False):
        m = re.search(r"сплит\s*(\d+)\s*:\s*1", str(r.kind))
        if m and "обратн" in str(r.kind) and str(r.status) == "provider_adjusted":
            out.append((r.ticker, pd.Timestamp(r.date), float(m.group(1))))
    return out


def events(strict: bool = True, units: bool = True, read_end=READ_END) -> pd.DataFrame:
    ev = svod_events(read_end)
    if strict:
        agg = aggregator_only_keys(sverka_rows(read_end))
        ev = ev[[(t, r, round(d, 9)) not in agg for t, r, d in zip(ev["ticker"], ev["record"], ev["dps"])]].reset_index(drop=True)
    if units:
        for t, d, k in split_factors():
            m = (ev["ticker"] == t) & (ev["record"] < d)
            ev.loc[m, "dps"] = ev.loc[m, "dps"] * k
    return ev


# ---------- календарь, цены ----------
def read_feat(cols: list, end: pd.Timestamp) -> pd.DataFrame:
    import pyarrow.parquet as pq
    assert end < READ_END
    typ = str(pq.read_schema(FEAT).field("date").type)
    flt = [("date", "<=", end)] if ("timestamp" in typ or "date" in typ) else [("date", "<=", end.strftime("%Y-%m-%d"))]
    f = pd.read_parquet(FEAT, columns=cols, filters=flt)
    f["date"] = pd.to_datetime(f["date"])
    assert f["date"].max() <= end
    return f[f["ticker"].isin(TICK)]


@lru_cache(maxsize=2)
def panel_dates(scope: str) -> pd.DataFrame:
    return read_feat(["date", "ticker"], PANEL_END[scope]).sort_values(["ticker", "date"]).reset_index(drop=True)


def calendar(scope: str) -> np.ndarray:
    return np.unique(panel_dates(scope)["date"].to_numpy("datetime64[ns]"))


def cal_ticker(scope: str) -> dict:
    p = panel_dates(scope)
    return {t: np.sort(g["date"].to_numpy("datetime64[ns]")) for t, g in p.groupby("ticker")}


@lru_cache(maxsize=2)
def closes(scope: str) -> pd.Series:
    out = []
    for t in TICK:
        b = pd.read_parquet(BARS / f"{t}.parquet", columns=["begin", "close"], filters=[("begin", "<", BAR_END[scope])])
        assert b["begin"].max() < BAR_END[scope]
        hm = b["begin"].dt.strftime("%H:%M")
        b = b[(hm >= "10:00") & (hm <= "18:40")].sort_values("begin")
        c = b.groupby(b["begin"].dt.normalize())["close"].last()
        out.append(pd.Series(c.to_numpy(float), index=pd.MultiIndex.from_arrays([[t] * len(c), c.index], names=["ticker", "date"])))
    return pd.concat(out)


def gap_date(record: pd.Timestamp, cal: np.ndarray, edge_nat: bool = True):
    """Первая сессия после последнего дня с дивидендом: S — последняя сессия ≤ реестра, last_cum = S − lag сессий (T+2 до 31.07.2023, далее T+1), гэп = следующая сессия.
    edge_nat: реестр позже последней сессии календаря → нет события (правило `t4c5`); False — гэп по сессиям ≤ реестра (без чтения будущих сессий)."""
    i = int(np.searchsorted(cal, np.datetime64(record), side="right")) - 1
    lag = 1 if record >= T1_SWITCH else 2
    if i < lag or (edge_nat and record > pd.Timestamp(cal[-1])):
        return pd.NaT
    return pd.Timestamp(cal[i - lag + 1])


def with_gap(ev: pd.DataFrame, cal: np.ndarray, edge_nat: bool = True) -> pd.DataFrame:
    g = [gap_date(r, cal, edge_nat) for r in ev["record"]]
    out = ev.assign(gap=g)
    return out[out["gap"].notna()].reset_index(drop=True)


def g2_rows(key: pd.DataFrame, ev: pd.DataFrame, cl: pd.Series, price_at: str = "date", pit: bool = True, log1p: bool = False) -> np.ndarray:
    """g² строки (d, бумага, t⁺): события бумаги с гэпом = t⁺ и ann ≤ d; P — закрытие дня `price_at` строки. log1p — запись ln(1 − x) через log1p (как у автора), для побитной сверки."""
    k = key[["date", "ticker", "tp"]].reset_index(drop=True)
    k["i"] = np.arange(len(k))
    m = k.merge(ev, left_on=["ticker", "tp"], right_on=["ticker", "gap"])
    if pit:
        m = m[m["ann"] <= m["date"]]
    s = m.groupby("i").agg(dps=("dps", "sum"), date=("date", "first"), tp=("tp", "first"), ticker=("ticker", "first"))
    p = np.array([cl.get((t, d), np.nan) for t, d in zip(s["ticker"], s[price_at])], float)
    x = s["dps"].to_numpy(float) / p
    ok = np.isfinite(x) & (x < 1.0)
    g2 = np.zeros(len(k))
    g2[s.index.to_numpy(int)[ok]] = (np.log1p(-x[ok]) if log1p else np.log(1.0 - x[ok])) ** 2
    return g2


def layer(lb0: np.ndarray, g2: np.ndarray) -> np.ndarray:
    out = np.array(lb0, float, copy=True)
    m = g2 > 0
    out[m] = np.log(np.exp(out[m]) + g2[m])
    return out


# ---------- оценка ----------
def qlike(y, f):
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def m17(key: pd.DataFrame, q: np.ndarray, years) -> float:
    yr = key["date"].dt.year.to_numpy()
    m = np.isin(yr, list(years))
    s = pd.Series(q[m]).groupby(key["ticker"].to_numpy()[m]).mean()
    assert len(s) == 17
    return float(s.mean())


def d_series(key: pd.DataFrame, q_base: np.ndarray, q_new: np.ndarray, years) -> np.ndarray:
    """D_t = Σ_k (q_base − q_new)/(17·n_k) по датам окна (сумма по датам = М17 базы − М17 новой)."""
    yr = key["date"].dt.year.to_numpy()
    m = np.isin(yr, list(years))
    tk = key["ticker"].to_numpy()[m]
    n = pd.Series(tk).map(pd.Series(tk).value_counts()).to_numpy(float)
    z = (q_base[m] - q_new[m]) / (17.0 * n)
    return pd.Series(z, index=key["date"].to_numpy()[m]).groupby(level=0).sum().sort_index().to_numpy()


def dm(D: np.ndarray, h: int) -> dict:
    T = len(D)
    lag = h - 1 + math.ceil(4 * (T / 100.0) ** (2.0 / 9.0))
    x = D - D.mean()
    v = float(x @ x) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(x[k:] @ x[:-k]) / T
    st = D.mean() / math.sqrt(v / T)
    hln = math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return dict(T=T, lag=lag, lrv=v, dm_hln=st * hln, p=float(sps.t.sf(st * hln, T - 1)))


def holm(p: list, m: int) -> list:
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj.tolist()


def block_boot_p(D: np.ndarray, block: int, B: int = 9999, seed: int = 20261201) -> float:
    """Круговой блочный бутстрап среднего D_t под H0 (центрирован): p = (1 + #{mean* ≥ mean})/(B + 1)."""
    rng = np.random.default_rng(seed)
    T = len(D)
    x = D - D.mean()
    nb = math.ceil(T / block)
    cnt, done = 0, 0
    while done < B:
        b = min(1000, B - done)
        st = rng.integers(0, T, (b, nb))
        idx = ((st[:, :, None] + np.arange(block)[None, None, :]) % T).reshape(b, -1)[:, :T]
        cnt += int((x[idx].mean(axis=1) >= D.mean()).sum())
        done += b
    return (1 + cnt) / (B + 1)
