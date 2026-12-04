"""Независимая реализация версии H22-18.ENSK1 на full (ансамбль F3 × MON → срез → пол → потолок → календарь → K1) по карточкам и DOPOLNENIE.
Без импорта lgbm_h22*, t4k1, t4c5, diag. Слои «срез/пол/потолок/календарь» — мои h22a_own / h22c_own (проверены в В3/В6), K1 — h22k_own (проверен в В7), здесь — окно full
(предикат даты < 2026-03-02 при чтении везде), календарь с экспирациями по видимости, свод/сверка/бары на full."""
from __future__ import annotations

import csv
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

PDIR = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/"
sys.path.insert(0, PDIR + "H22K")
import h22k_own as K  # noqa: E402

C, O = K.C, K.O
R = K.R
SCR = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h22kf/"
LIM = pd.Timestamp("2026-03-02")
AUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/"
H, T1_OT = 22, pd.Timestamp("2023-07-31")
F3_FULL = R + "data/regen/gl3v/T3/T3c3.F3.full.h22.s0.parquet"
MON_FULL = R + "data/regen/gl3v/T4/T4K3.MON.full.h22.s{}.parquet"


def _read(path, cols):
    t = ds.dataset(path).to_table(columns=cols, filter=ds.field("date") < LIM.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    assert t["date"].max() < LIM
    return t


def read_panel():
    t = _read(R + "moex_volatility/data/features/features_all.parquet", ["date", "ticker", "rv"])
    return t[t["ticker"].isin(O.TICK)].sort_values(["ticker", "date"]).reset_index(drop=True)


def read_f(path):
    t = _read(path, ["date", "ticker", "rv", "f"])
    return t[(t["date"] >= "2017-01-01") & (t["date"] <= "2025-12-31")].reset_index(drop=True)


def _csv_until(path, **kw):
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        rows = [r for r in rd if r and pd.Timestamp(r[0]) < LIM]
    return pd.DataFrame(rows, columns=head)


def read_days():
    d = _csv_until(R + "data/calendar/torgovye_dni_moex.csv")
    return pd.to_datetime(d["date"]).sort_values().reset_index(drop=True)


def read_exp():
    e = _csv_until(R + "data/calendar/expirations.csv")
    for c in ("date", "known_from", "known_to"):
        e[c] = pd.to_datetime(e[c].replace("", None))
    return e[["date", "known_from", "known_to"]]


def exp_visible(e, d):
    m = (e["known_from"] <= d) & (e["known_to"].isna() | (e["known_to"] >= d))
    return e.loc[m, "date"]


def cat2(ts, exp_dates):
    ts = pd.DatetimeIndex(ts)
    dow, day = np.asarray(ts.dayofweek), np.asarray(ts.day)
    third = (dow == 3) & (day >= 15) & (day <= 21)
    q = np.asarray(ts.isin(pd.DatetimeIndex(exp_dates)))
    return np.where(dow >= 5, 2, np.where(q, 1, np.where(third, 0, 3 + np.minimum(dow, 4)))).astype(int)


def calendar_full(X, dates_u, days, exp):
    """M[d, cat] — PIT-коэффициенты (расширяющееся окно j ≤ d, ≥ 3 дат); tcat[d] — категория t⁺ (календарь и экспирации, видимые на d; год виден с 1 января); tgt[d] — t⁺."""
    xi = X.index.to_numpy("datetime64[ns]")
    dev = X["dev"].to_numpy()
    ok = np.isfinite(dev)
    M = np.zeros((len(dates_u), 8))
    tcat = np.full(len(dates_u), -1)
    tgt = np.full(len(dates_u), np.datetime64("NaT"), dtype="datetime64[ns]")
    dnp, dyr = days.to_numpy("datetime64[ns]"), days.dt.year.to_numpy()
    cache = {}
    for r, d in enumerate(pd.DatetimeIndex(dates_u)):
        ev = exp_visible(exp, d)
        key = tuple(ev.to_numpy("datetime64[ns]").astype("int64"))
        if key not in cache:
            cache[key] = cat2(X.index, ev)
        cj = cache[key]
        pos = int(np.searchsorted(xi, d.to_datetime64(), side="right"))
        m = ok[:pos]
        if m.any():
            tot = dev[:pos][m].mean()
            for c in range(8):
                s = m & (cj[:pos] == c)
                if s.sum() >= 3:
                    M[r, c] = dev[:pos][s].mean() - tot
        vis = dnp[dyr <= d.year]
        i = int(np.searchsorted(vis, d.to_datetime64()))
        if i < len(vis) and vis[i] == d.to_datetime64() and i + H < len(vis):
            tgt[r] = vis[i + H]
            tcat[r] = int(cat2([pd.Timestamp(vis[i + H])], ev)[0])
    return M, tcat, tgt


def gmix(a, b, w=0.5):
    return np.exp((1 - w) * np.log(a) + w * np.log(b))


class Ctx:
    """Кадр D (ключи F3, якоря, t⁺ панели), рыночные ряды, календарь; все входы уже усечены вызывающим."""

    def __init__(self, P, F3, days, exp):
        self.P, self.days, self.exp = P, days, exp
        self.D = O.prep(O.frame(P, F3))
        self.X = C.market(P)
        self.du = np.sort(self.D["date"].unique())
        self.M, self.tcat, self.tgt = calendar_full(self.X, self.du, days, exp)
        self.coef = C.coef_rows(self.D, self.du, self.M, self.tcat)
        self.tp_cal = self.tgt[np.searchsorted(self.du, self.D["date"].to_numpy("datetime64[ns]"))]

    def stages(self, f3, mon):
        """Ступени версии (до K1) на данных ctx: F3 → ансамбль → срез → пол → потолок → календарь."""
        D, X = self.D, self.X
        pre = gmix(f3, mon)
        sl, _ = O.S2(D, pre)
        fl, _ = O.S1(D, sl)
        on = np.nan_to_num(C.rows(D, X, C.regime(X).astype(float))).astype(bool)
        cap = C.cap_pit(D, fl, on, C.rows(D, X, X["L504"].to_numpy()))[0]
        cal = C.cal_pit(D, cap, self.coef)[0]
        return {"F3": f3, "ENS": pre, "SLICE": sl, "FLOOR": fl, "CAP": cap, "CAL": cal}


# ---------- события, гэп, цена ----------
def _hosts(u):
    return {h.lower().removeprefix("www.") for h in re.findall(r"https?://([^/\s;)]+)", u or "")}


def read_svod_full():
    rows = []
    with open(R + "docs/issledovaniya/div_sverka_svod.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["record_date"] and r["record_date"] < LIM.strftime("%Y-%m-%d"):
                rows.append(r)
    e = pd.DataFrame(rows)
    for c in ("record_date", "announce_pit"):
        e[c] = pd.to_datetime(e[c].replace("", None))
    e["dps"] = pd.to_numeric(e["dps_rub"], errors="coerce")
    for c in ("godna", "godna_korr"):
        e[c] = e[c].astype(int)
    return e


def read_sverka_full():
    files = sorted((p for p in glob.glob(R + "docs/issledovaniya/*div_sverka*_*.csv") if not p.endswith("svod.csv")), key=lambda p: ("sverka2" in p, p))
    by = {}
    lim = LIM.strftime("%Y-%m-%d")
    for p in files:
        with open(p, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["record_date"] and r["record_date"] < lim:
                    wf = r["src_tablica"] != "2017_2021"
                    dps = pd.to_numeric(r["dps_rub"], errors="coerce")
                    by[(r["ticker"], r["record_date"], r["src_tablica"], float(dps) if wf and pd.notna(dps) else None)] = r
    seen = {}
    for r in by.values():
        dps = pd.to_numeric(r["dps_rub"], errors="coerce")
        seen[(r["ticker"], r["record_date"], round(float(dps), 9) if pd.notna(dps) else None)] = r
    return seen


def agg_keys(sv):
    out = set()
    for (t, rd, d), r in sv.items():
        tip, h = r.get("tip_istochnika") or "", _hosts(r.get("source2_url"))
        if not (tip.startswith("pervichnoe") or "emitent" in tip) and h and h <= K.AGR:
            out.add((t, rd, d))
    return out


def split_factors():
    out = []
    with open(R + "data/corporate_actions.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            m = re.search(r"обратный сплит\s*(\d+)\s*:\s*1", str(r["kind"]))
            if m and r["status"] == "provider_adjusted":
                out.append((r["ticker"], pd.Timestamp(r["date"]), float(m.group(1))))
    return out


def classify_svod(strict=True):
    """Каждая строка свода (реестр < 2026-03-02) → причина: ok / dps<=0 / godna_korr0 / no_announce / godna0 / agg."""
    e = read_svod_full()
    agg = agg_keys(read_sverka_full())
    why = []
    for r in e.itertuples():
        if not (r.dps > 0):
            why.append("dps<=0")
        elif r.godna_korr != 1:
            why.append("godna_korr0")
        elif pd.isna(r.announce_pit):
            why.append("no_announce")
        elif strict and r.godna != 1:
            why.append("godna0")
        elif (r.ticker, r.record_date.strftime("%Y-%m-%d"), round(float(r.dps), 9)) in agg:
            why.append("agg")
        else:
            why.append("ok")
    e["why"] = why
    f = split_factors()
    e["dps_b"] = e["dps"]
    for t, d, k in f:
        e.loc[(e["ticker"] == t) & (e["record_date"] < d), "dps_b"] = e["dps"] * k
    return e


def gap_date(rd, cal):
    i = int(np.searchsorted(cal, rd.to_datetime64(), side="right")) - 1
    lag = 1 if rd >= T1_OT else 2
    return pd.NaT if i < lag else pd.Timestamp(cal[i - lag + 1])


def with_gap(e, cal):
    e = e.copy()
    e["gap"] = [gap_date(r, cal) for r in e["record_date"]]
    return e


def bars_full(cache=SCR + "close_full.parquet"):
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    out = []
    for t in O.TICK:
        b = ds.dataset(R + f"data/iss_check/bars_10m_full/{t}.parquet").to_table(
            columns=["begin", "open", "close"], filter=ds.field("begin") < LIM.to_pydatetime()).to_pandas().sort_values("begin")
        assert b["begin"].max() < LIM
        tt = b["begin"].dt.strftime("%H:%M")
        m = b[(tt >= "10:00") & (tt <= "18:40")]
        g = m.groupby(m["begin"].dt.normalize())
        x = pd.DataFrame({"open": g["open"].first(), "close": g["close"].last()})
        x["ticker"] = t
        out.append(x.rename_axis("date").reset_index())
    r = pd.concat(out, ignore_index=True)
    os.makedirs(SCR, exist_ok=True)
    r.to_parquet(cache)
    return r


def m17(D, f, mask=None):
    y = D["rv"].to_numpy()
    q = pd.DataFrame({"t": D["ticker"].to_numpy(), "q": O.ql(y, f)})
    if mask is not None:
        q = q[mask]
    return float(q.groupby("t")["q"].mean().mean())
