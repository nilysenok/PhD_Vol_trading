"""Л4: цепочка «позиции → напечатанный Шарп» S3/S4 (daily, 2022–2025).

Напечатанный Шарп считает moex_volatility/scripts/stage5c_extended_portfolio.py (импортируется, не правится;
его выходы перенаправляются во временный каталог вне репозитория). Данные после 2026-02-27 не читаются.
"""
import hashlib
import importlib.util
import tempfile
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MV = ROOT / "moex_volatility"
STRAT = MV / "results/final/strategies"
WF = STRAT / "walkforward"
EXT_CSV = STRAT / "msp/extended_perstrat.csv"
S5C = MV / "scripts/stage5c_extended_portfolio.py"
S3C = MV / "scripts/stage3c_bcd_30phases.py"
C22A = ROOT / "docs/plany/trend/perezapusk/c22a"
KR_MACRO = ROOT / "moex_discovery/data/external/macro/raw/key_rate_cbr.parquet"
KR_VLAD = ROOT / "fastbt/rates/key_rate_cbr_vladelec.csv"
OUT = ROOT / "docs/plany/trend/sharpe_pech"
CUTOFF = pd.Timestamp("2026-02-27")
STRATS = ["S3", "S4"]
APPS = ["A", "B", "C", "D"]
V4NAME = {"S3_Donchian": "S3", "S4_Supertrend": "S4"}
TICKERS = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB",
           "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
KEYS = ["strategy", "approach", "selection", "weight_scheme", "comm_label"]
PRINTED = {("S3", "A"): 0.62, ("S3", "B"): 0.65, ("S3", "C"): 1.36, ("S3", "D"): 1.81,
           ("S4", "A"): 0.92, ("S4", "B"): 1.01, ("S4", "C"): 1.62, ("S4", "D"): 1.96}
PRINTED_TRADES = {("S3", "tpy"): 4.0, ("S4", "tpy"): 2.8, ("S3", "wr"): 51.6, ("S4", "wr"): 52.2}
TOL = {"sharpe_trading": 0.0015, "sharpe_excess": 0.0015, "sharpe_excess_9pct": 0.0015,
       "ann_ret": 0.015, "exposure": 0.15}  # 1,5 единицы последнего напечатанного разряда
DEFINITION = (
    "Шарп(напечатанный) = mean(excess)·√252 / std(total, ddof=1); excess = total − rf_d·cal_days; "
    "total = Σ_i w_i·(g_i − c·|Δp_i|) + (1−E)⁺·rf_d·cal_days − (E−1)⁺·(rf+0,02)/365; "
    "E = Σ_i w_i·|p_i|; rf_d = ключевая ставка/365; cal_days — календарные дни между строками; c = 0,0005 (inst)."
)


def clip_date(df, col="date", cutoff=CUTOFF):
    """Обрезка date <= cutoff сразу после чтения."""
    return df[pd.to_datetime(df[col]) <= cutoff].reset_index(drop=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def kr_series(kind):
    """Ряд ключевой ставки (доля годовых, индекс — даты, до 27.02.2026)."""
    if kind == "macro":
        k = clip_date(pd.read_parquet(KR_MACRO))
        return k.set_index(pd.to_datetime(k["date"]))["value"].sort_index() / 100.0
    if kind == "vladelec":
        k = pd.read_csv(KR_VLAD, comment="#")
        k.index = pd.to_datetime(k["data_vstupleniya"])
        s = k["stavka_pct"].sort_index() / 100.0
        full = pd.date_range(s.index[0], CUTOFF, freq="D")
        return s.reindex(full, method="ffill")
    if kind == "flat016":  # заглушка stage5c:90–92 (рабочие дни, 0,16)
        return pd.Series(0.16, index=pd.bdate_range("2019-01-01", "2026-06-01"), name="key_rate")
    raise ValueError(kind)


def load_stage5c(outdir):
    """Импорт stage5c без правки; все его записи уходят в outdir (временный каталог)."""
    spec = importlib.util.spec_from_file_location("stage5c_ext", S5C)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    outdir = Path(outdir)
    m.MSP_DIR = outdir
    m.EXT_RET_DIR = outdir
    m.LOG_PATH = outdir / "stage5c.log"
    m.STRATEGIES = list(STRATS)
    return m


def read_saved(app):
    d = clip_date(pd.read_parquet(WF / f"wf_positions_{app}.parquet"))
    d["date"] = pd.to_datetime(d["date"])
    return d[d["strategy"].isin(STRATS)].reset_index(drop=True)


def read_c22a(app):
    """Позиции перезапуска Л3 в формате wf_positions: daily, 2022–2025, S3_Donchian → S3."""
    parts = [pd.read_parquet(C22A / f"pos_{t}.parquet") for t in TICKERS]
    d = clip_date(pd.concat(parts, ignore_index=True))
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d["tf"] == "daily") & (d["approach"] == app) & (d["date"] >= "2022-01-01") & (d["date"] <= "2025-12-31")]
    d = d.assign(strategy=d["strategy"].map(V4NAME), year=d["test_year"])
    d = d[d["strategy"].isin(STRATS)]
    return d[["date", "ticker", "strategy", "year", "position", "daily_gross_return"]].reset_index(drop=True)


def read_positions(source):
    rd = read_saved if source == "saved" else read_c22a
    return {a: rd(a) for a in APPS}


def run_variants(pos, kr):
    """Все варианты stage5c.run_part1 (3 выбора бумаг × 5 весов × 2 комиссии) для S3, S4 и 4 подходов."""
    with tempfile.TemporaryDirectory() as td:
        m = load_stage5c(td)
        res, _ = m.run_part1(pos, kr)
    return res


def tol_ok(col, a, b):
    return bool(abs(a - b) <= TOL[col])


def compare_old(new, old):
    """Построчное сверка с extended_perstrat.csv (inst и std) по ключу варианта."""
    old = old[old["strategy"].isin(STRATS)]
    j = new.merge(old, on=KEYS, suffixes=("_n", "_o"))
    for c in TOL:
        j[c + "_d"] = j[c + "_n"] - j[c + "_o"]
    return j


def summary_by_kr(cmp_df):
    """Сводка расхождений: число строк в допуске и максимум |Δ| по столбцам."""
    rows = []
    for c in TOL:
        d = cmp_df[c + "_d"].abs()
        rows.append({"column": c, "n": len(d), "n_in_tol": int((d <= TOL[c]).sum()),
                     "mean_abs": float(d.mean()), "max_abs": float(d.max())})
    return pd.DataFrame(rows)


def cells_table(new, old):
    """8 ячеек (стратегия × подход, комиссия inst): напечатано, сохранённый best_variant, пересчёт, все 15 вариантов."""
    rows = []
    for (s, a), pr in PRINTED.items():
        o = old[(old["strategy"] == s) & (old["approach"] == a) & (old["comm_label"] == "inst")]
        n = new[(new["strategy"] == s) & (new["approach"] == a) & (new["comm_label"] == "inst")]
        ob = o[o["best_variant"]].iloc[0]
        nb = n.loc[n["sharpe_trading"].idxmax()]
        at_old = n[(n["selection"] == ob["selection"]) & (n["weight_scheme"] == ob["weight_scheme"])].iloc[0]
        ew = n[(n["selection"] == "ALL") & (n["weight_scheme"] == "EW")].iloc[0]
        rows.append({
            "strategy": s, "approach": a, "printed": pr,
            "old_best": f"{ob['selection']}/{ob['weight_scheme']}", "old_best_excess": ob["sharpe_excess"],
            "new_best": f"{nb['selection']}/{nb['weight_scheme']}", "new_best_excess": nb["sharpe_excess"],
            "new_at_old_best_excess": at_old["sharpe_excess"], "new_at_old_best_trading": at_old["sharpe_trading"],
            "old_best_trading": ob["sharpe_trading"],
            "ew_all_excess": ew["sharpe_excess"], "mean_excess_15": n["sharpe_excess"].mean(),
            "min_excess_15": n["sharpe_excess"].min(), "max_excess_15": n["sharpe_excess"].max(),
            "n_variants": len(n)})
    return pd.DataFrame(rows)


def pos_equal(saved, other):
    """Сверка позиций двух источников по ключу (strategy, ticker, date): доля равных, max|Δ|, только в одном."""
    k = ["strategy", "ticker", "date"]
    j = saved.merge(other, on=k, how="outer", suffixes=("_s", "_o"), indicator=True)
    both = j[j["_merge"] == "both"]
    d = (both["position_s"] - both["position_o"]).abs()
    return {"n_both": int(len(both)), "share_same": float((d == 0).mean()), "max_dpos": float(d.max()),
            "only_saved": int((j["_merge"] == "left_only").sum()), "only_other": int((j["_merge"] == "right_only").sum())}


def trade_stats(posdf, comm=0.0005):
    """Сделки в год и доля прибыльных по логике calc_excess_sharpe (stage3b_reoptimize_b.py:228–268):
    по ячейке (бумага, год); net = pos·lr − |Δpos|·comm; сделка — отрезок |pos|>1e-8; прибыльна, если Σnet > 0."""
    out = []
    for (s, t, y), g in posdf.groupby(["strategy", "ticker", "year"]):
        g = g.sort_values("date")
        pm = g["position"].values
        gross = g["daily_gross_return"].values
        n = len(pm)
        if n < 20:
            continue
        net = gross - np.abs(np.diff(pm, prepend=0.0)) * comm
        nt = nw = 0
        in_t = False
        tr = 0.0
        for i in range(n):
            if abs(pm[i]) > 1e-8 and not in_t:
                in_t, tr = True, 0.0
            if in_t:
                tr += net[i]
                nxt = abs(pm[i + 1]) if i + 1 < n else 0.0
                if i == n - 1 or nxt < 1e-8:
                    nt += 1
                    nw += tr > 0
                    in_t = False
        out.append({"strategy": s, "ticker": t, "year": y, "n_trades": nt, "n_win": int(nw),
                    "tpy": nt / max(n / 252, 0.01), "wr": (nw / nt * 100 if nt else 0.0)})
    return pd.DataFrame(out)


def trade_summary(ts):
    rows = []
    for s, g in ts.groupby("strategy"):
        rows.append({"strategy": s, "tpy_mean_cells": g["tpy"].mean(), "wr_mean_cells": g["wr"].mean(),
                     "wr_pooled": g["n_win"].sum() / max(g["n_trades"].sum(), 1) * 100,
                     "wr_mean_cells_with_trades": g.loc[g["n_trades"] > 0, "wr"].mean(),
                     "n_cells": len(g), "n_trades": int(g["n_trades"].sum())})
    return pd.DataFrame(rows)


def pech_excess_sharpe(gross, pos, w, rf_ann, cal_days, comm):
    """Независимая запись напечатанного Шарпа (одна выборка дат). gross, pos: (дни × бумаги); w — веса бумаг;
    rf_ann — ставка (годовая доля) по дням; comm — доля за |Δpos|. Мутации — в тесте, на копии этого кода."""
    gross, pos = np.asarray(gross, float), np.asarray(pos, float)
    dp = np.abs(np.diff(pos, axis=0, prepend=0.0))
    trading = (gross - dp * comm) @ w
    expo = np.abs(pos) @ w
    rf_d = np.asarray(rf_ann, float) / 365.0
    fdr = np.maximum(0.0, 1.0 - expo) * rf_d * cal_days
    mg = np.maximum(0.0, expo - 1.0) * (np.asarray(rf_ann, float) + 0.02) / 365.0
    total = trading + fdr - mg
    excess = total - rf_d * cal_days
    sd = np.std(total, ddof=1)
    return float(np.mean(excess) * sqrt(252) / sd) if sd > 1e-12 else 0.0


def replay_b_stage3c(outdir):
    """Повтор отбора B по логике stage3c_bcd_30phases.py (фазы B.01–B.10, S3/S4; импорт без правки).
    Возвращает (позиции B по ячейкам, журнал фаз, таблица результатов)."""
    spec = importlib.util.spec_from_file_location("stage3c_ext", S3C)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.LOG_PATH = Path(outdir) / "stage3c.log"
    m.STRATEGIES = list(STRATS)
    a = clip_date(pd.read_parquet(m.APOS_PATH))
    a["date"] = pd.to_datetime(a["date"])
    oh = clip_date(pd.read_parquet(m.OHLCV_PATH))
    vp = clip_date(pd.read_parquet(m.VPRED_PATH))
    kr = kr_series("macro")  # ставка в выборе фаз не участвует (trading_sharpe без rf)
    td = {t: m.prepare_ticker_data(t, oh, vp, kr) for t in m.TICKERS}
    td = {t: v for t, v in td.items() if v is not None}
    ap = m.build_a_positions_dict(a, td)
    ash = m.compute_a_sharpes(td, ap)
    res, pos = {}, {}
    for pid, ot, grid, _desc, sf in m.PHASE_DEFS:
        if pid[0] == "B":
            res[pid], pos[pid] = m.run_phase(pid, ot, grid, sf, td, ap, ash)
    best, log = m.select_best_phase_per_type(res, pos, ash)
    rows = []
    for (sid, tk, y), arr in best["B"].items():
        d = td[tk]["dates"]
        lo, hi = np.searchsorted(d, pd.Timestamp(f"{y}-01-01")), np.searchsorted(d, pd.Timestamp(f"{y + 1}-01-01"))
        rows.append(pd.DataFrame({"date": d[lo:hi], "ticker": tk, "strategy": sid, "year": y,
                                  "position": np.round(arr[lo:hi], 6)}))
    return pd.concat(rows, ignore_index=True), log["B"], pd.concat(res.values(), ignore_index=True)
