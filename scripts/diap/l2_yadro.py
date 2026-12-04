"""L2: ядро пересчёта метрик S5/S6 из сохранённых позиций (формулы исходных скриптов).

Источники формул (moex_volatility/scripts/):
  stage5_msp.py   — позиции, чистая доходность, EW-портфель, метрики, статистика по бумагам;
  stage5b_perstrat_portfolio.py — взвешенные портфели (W1..W3), walk-forward веса.
Определение метрик — исходное (Д7): в сравнении с напечатанным не меняется.
"""
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STR = ROOT / "moex_volatility/results/final/strategies"
RATE_VLADELEC = ROOT / "fastbt/rates/key_rate_cbr_vladelec.csv"
BPY = 252  # stage5_msp.py:44
COMM = 0.0005  # stage5_msp.py:58, comm_label "inst" (0,05 %)
LAST = pd.Timestamp("2026-02-03")  # данные позже не читаются
OOS_YEARS = [2022, 2023, 2024, 2025]  # stage5_msp.py:52
SCHEMES = ["W1_EW", "W2_InvVol", "W3_RiskParity"]


def load_pos(app, strat):
    """stage5_msp.py:94-113: wf_positions_{app}.parquet, одна стратегия."""
    d = pd.read_parquet(STR / f"walkforward/wf_positions_{app}.parquet")
    d = d[(d["strategy"] == strat) & (d["date"] <= LAST)]
    return d.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_rf_stored():
    """Ставка, по которой считались печати: rf_daily*365 из msp_positions.parquet
    (исходный cbr_key_rate.parquet на Desktop отсутствует; docs/fastbt_spec.md:130)."""
    m = pd.read_parquet(STR / "msp/msp_positions.parquet", columns=["rf_daily", "variant"])
    x = m[m["variant"] == "S5_A_inst"]["rf_daily"] * 365.0
    return x[x.index <= LAST]


def load_rf_vladelec():
    """Ставка ЦБ по датам вступления в силу (владелец, 27.10.2026), ступенчатая."""
    f = pd.read_csv(RATE_VLADELEC, comment="#", parse_dates=["data_vstupleniya"])
    s = f.set_index("data_vstupleniya")["stavka_pct"].sort_index() / 100.0
    return s.reindex(pd.date_range(s.index[0], LAST)).ffill()


def gross_from_prices(d, ohlcv=None):
    """Проверка по ценам: daily_gross_return[t] = position[t]·ln(close[t+1]/close[t]) —
    позиция, принятая на закрытии t, зарабатывает следующий день (docs/fastbt_spec.md:69).
    Возвращает ряд расчётной доходности (цены после LAST не читаются)."""
    o = ohlcv if ohlcv is not None else pd.read_parquet(STR / "data/ohlcv_daily_full.parquet")
    o = o[o["date"] <= LAST].sort_values(["ticker", "date"]).copy()
    o["lr_next"] = np.log(o.groupby("ticker")["close"].shift(-1) / o["close"])
    m = d[["ticker", "date", "position"]].merge(o[["ticker", "date", "lr_next"]], on=["ticker", "date"], how="left")
    return (m["position"] * m["lr_next"].fillna(0.0)).values


def ticker_net(d, comm=COMM):
    """stage5_msp.py:176-186: dp = diff(pos, prepend=0), net = gross - |dp|*comm — по каждой бумаге."""
    d = d.copy()
    dp = d.groupby("ticker")["position"].diff()
    d["dp"] = dp.fillna(d["position"]).abs()  # первая строка бумаги: prepend 0
    d["net"] = d["daily_gross_return"] - d["dp"] * comm
    d["abs_pos"] = d["position"].abs()
    return d


def finish(port, rf):
    """stage5_msp.py:210-228: FDR, маржа, total, excess; rf — годовая доля, ffill/bfill."""
    kr = rf.reindex(port.index).ffill().bfill()
    cal = np.ones(len(port))
    idx = port.index
    cal[1:] = (idx[1:] - idx[:-1]).days
    port = port.copy()
    port["rf_daily"] = kr.values / 365.0
    port["cal_days"] = cal
    e = port["portfolio_exposure"].values
    port["fdr"] = np.maximum(0.0, 1.0 - e) * port["rf_daily"].values * cal
    port["margin_cost"] = np.maximum(0.0, e - 1.0) * (kr.values + 0.02) / 365.0
    port["portfolio_total"] = port["portfolio_return"] + port["fdr"] - port["margin_cost"]
    port["excess"] = port["portfolio_total"] - port["rf_daily"] * cal
    return port


def portfolio_ew(d, rf, comm=COMM):
    """stage5_msp.py:164-231: равный вес по бумагам, имеющим строку на дату (groupby mean)."""
    t = ticker_net(d, comm)
    g = t.groupby("date").agg(portfolio_return=("net", "mean"),
                              portfolio_exposure=("abs_pos", "mean"),
                              turnover=("dp", "mean")).sort_index()
    return finish(g, rf)


def _sharpe(x, den):
    s = np.std(den, ddof=1)
    return float(np.mean(x) * sqrt(BPY) / s) if s > 1e-12 else 0.0


def metrics(port):
    """stage5_msp.py:236-327 (compute_metrics) — те же формулы; плюс ann_ret_trading и
    sharpe_excess_std_excess (знаменатель std(excess) вместо std(total) — см. L2_OTCHET)."""
    tot, exc = port["portfolio_total"].values, port["excess"].values
    trd, ex = port["portfolio_return"].values, port["portfolio_exposure"].values
    n = len(tot)
    yrs = max(n / BPY, 0.01)
    dd = np.maximum.accumulate(np.cumsum(tot)) - np.cumsum(tot)
    ddt = np.maximum.accumulate(np.cumsum(trd)) - np.cumsum(trd)
    return {
        "sharpe": _sharpe(exc, tot), "sharpe_trading": _sharpe(trd, trd),
        "sharpe_excess_std_excess": _sharpe(exc, exc),
        "ann_ret": float(np.sum(tot) / yrs * 100), "ann_ret_trading": float(np.sum(trd) / yrs * 100),
        "ann_vol": float(np.std(tot, ddof=1) * sqrt(BPY) * 100),
        "max_dd": float(dd.max() * 100), "max_dd_trading": float(ddt.max() * 100),
        "exposure": float(np.mean(ex) * 100), "n_days": n,
    }


def per_ticker_stats(sub, comm=COMM):
    """stage5_msp.py:117-161: статистика одной бумаги (sub — строки бумаги по датам)."""
    pos = sub["position"].values
    net = sub["daily_gross_return"].values - np.abs(np.diff(pos, prepend=0.0)) * comm
    n = len(net)
    yrs = max(n / BPY, 0.01)
    s = np.std(net, ddof=1)
    entries = int(np.sum((np.abs(pos[1:]) > 0) & (np.abs(pos[:-1]) == 0)))
    cum = np.cumsum(net)
    act = net[np.abs(pos) > 0]
    return {"sharpe_trading": float(np.mean(net) * sqrt(BPY) / s) if s > 1e-12 else 0.0,
            "ann_ret_pct": float(np.sum(net) / yrs * 100),
            "exposure": float(np.mean(np.abs(pos)) * 100), "entries": entries,
            "trades_yr": entries / yrs,
            "max_dd_pct": float((np.maximum.accumulate(cum) - cum).max() * 100),
            "win_rate": float(np.mean(act > 0) * 100) if len(act) else 0.0, "n_days": n}


def stats_table(d, by_year=False, comm=COMM):
    """Статистика по бумагам (и годам при by_year); бумаги короче 30 строк пропускаются (:130)."""
    rows = []
    for tk, g in d.groupby("ticker"):
        parts = [("all", g)] if not by_year else [(int(y), s) for y, s in g.groupby(g["date"].dt.year)]
        for yr, sub in parts:
            if len(sub) >= (30 if not by_year else 2):
                r = per_ticker_stats(sub.sort_values("date").reset_index(drop=True), comm)
                rows.append({"ticker": tk, "year": yr, **r})
    return pd.DataFrame(rows)
