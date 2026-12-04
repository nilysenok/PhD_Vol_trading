"""Перебор определений показателей S3/S4 (Л2). Каждое определение — со строкой кода диссертации."""
from __future__ import annotations

import numpy as np
import pandas as pd

from metriki_lib import (BPY, COMM, calendar_factor, ew_frame, load_key_rate, max_dd_cumprod,
                         max_dd_cumsum, net_returns, per_ticker, sharpe_excess_ch4, sharpe_plain,
                         sharpe_unified, trades)

CC = "moex_volatility/scripts/"
SRC = {
    "SH1": CC + "calc_final_comparison.py:27-43 (calc_metrics: mean*252/std*sqrt252, ddof=1) на EW net",
    "SH2": "как SH1, ddof=0 (подложенная мутация, в коде диссертации нет)",
    "SH3": CC + "calc_final_comparison.py:27 на EW gross (без комиссии)",
    "SH4": CC + "strategies_walkforward_v4.py:359-370 (calc_sharpe_v4) по бумаге, среднее по 17 бумагам",
    "SH5": "как SH4, медиана по бумагам (в коде диссертации агрегата-медианы нет)",
    "SH6": CC + "strategies_walkforward_v4.py:359 без комиссии, среднее по бумагам",
    "SH7": CC + "chapter4_master.py:81-95 (calc_excess_sharpe: ФДР = (1-|pos|)*КС/365*кал.дни), среднее по бумагам",
    "SH8": CC + "unified_sharpe.py:49-62 (unified_sharpe: (CAGR-CAGR(КС))/(std*sqrt252)), среднее по бумагам (main, блок «СВОДНАЯ ТАБЛИЦА»)",
    "SH9": CC + "chapter4_master.py:81-95 на EW-портфеле (позиции и net усреднены по бумагам)",
    "SH10": CC + "unified_sharpe.py:49-62 на EW-портфеле",
    "SH11": CC + "calc_final_comparison.py:225 (ФДР = КС-1,5 %) + unified_sharpe.py:49 на EW-портфеле",
    "SH12": CC + "strategies_walkforward_v4.py:1338 (MeanSharpe = среднее Шарпов бумага-год, calc_metrics_v4:375)",
    "SH13": CC + "unified_sharpe.py:49 со ставкой КС-1,5 %, среднее по бумагам",
    "SH14": CC + "chapter4_master.py:81 со ставкой КС-1,5 %, EW-портфель",
    "SH15": CC + "calc_final_comparison.py:280 (total_r = EW net + (1-exp)*MMF/365 за торговый день; Шарп без вычета ставки)",
    "SH16": CC + "calc_final_comparison.py:15 (COMM=0,0040) + :27 на EW net",
    "RET1": CC + "calc_final_comparison.py:27-35 (mean*252*100) EW net",
    "RET2": CC + "strategies_walkforward_v4.py:375-395 (ann_ret = mean*252) по бумаге, среднее по бумагам",
    "RET3": "CAGR EW net (в коде диссертации нет)",
    "RET4": CC + "strategies_walkforward_v4.py:1339 (AnnReturn = среднее ann_ret_pct бумага-год)",
    "RET5": CC + "calc_final_comparison.py:27 EW gross (без комиссии)",
    "EXP1": CC + "chapter4_master.py:86,95 (mean|pos|*100) по бумаге, среднее по бумагам",
    "EXP2": "mean|pos| по всем строкам бумага-день (веса = число дней; в коде диссертации нет)",
    "EXP3": CC + "strategies_walkforward_v4.py:375-385,1342 (доля ненулевых баров, среднее бумага-год)",
    "TR1": CC + "strategies_walkforward_v4.py:375-405,1343 (trades_per_yr = сделки/max(n/252;0,5)), среднее бумага-год",
    "TR2": CC + "strategies_walkforward_v4.py:1343 (n_trades — среднее число сделок бумага-год)",
    "TR3": CC + "chapter4_master.py:96-107 (сделки/(n/252)) по непрерывному ряду бумаги, среднее по бумагам",
    "TR4": "как TR3, смена знака = новая сделка (в коде диссертации нет)",
    "WR1": CC + "strategies_walkforward_v4.py:375-405,1344 (WinRate = среднее по бумага-год)",
    "WR2": CC + "chapter4_master.py:96-109 (доля сделок с суммой net > 0), пул всех сделок, непрерывный ряд",
    "WR3": "как WR2, смена знака = новая сделка (в коде диссертации нет)",
    "DD1": CC + "calc_final_comparison.py:27-43 (просадка cumprod) EW net",
    "DD2": CC + "strategies_walkforward_v4.py:416-427 (cumsum) EW net",
    "DD3": CC + "strategies_walkforward_v4.py:416-427, среднее по бумагам, непрерывный ряд",
    "DD4": CC + "strategies_walkforward_v4.py:416-427, худшая бумага, непрерывный ряд",
    "DD5": CC + "strategies_walkforward_v4.py:1341 (MaxDD = среднее max_dd_pct бумага-год, cumsum)",
    "DD6": CC + "calc_final_comparison.py:27-43 (cumprod), среднее по бумагам",
    "DD7": CC + "calc_final_comparison.py:27-43 (cumprod), худшая бумага",
    "DD8": "худший бумага-год (cumsum; в коде диссертации нет)",
}


def _pt(pos: pd.DataFrame, strat: str, app: str, end, comm: float = COMM):
    s = per_ticker(pos, strat, app, end)
    return s, ew_frame(s, comm)


def _ty(s: dict, comm: float = COMM) -> pd.DataFrame:
    """Метрики бумага-год по calc_metrics_v4 (strategies_walkforward_v4.py:375-413)."""
    rows = []
    for t, x in s.items():
        for y, g in x.groupby("test_year"):
            p = g["position"].to_numpy(float)
            r = net_returns(g, comm)
            n = len(p)
            tr = trades(p, r)
            rows.append(dict(ticker=t, year=int(y), sharpe=sharpe_plain(r), ret=r.mean() * BPY * 100,
                             dd=max_dd_cumsum(r) * 100, expo=float(np.count_nonzero(p)) / n * 100,
                             ntr=len(tr), tpy=len(tr) / max(n / BPY, 0.5),
                             win=(sum(v > 0 for v in tr) / len(tr) * 100) if tr else 0.0))
    return pd.DataFrame(rows)


def sharpe_defs(pos, strat, app, end, kr) -> dict[str, float]:
    s, f = _pt(pos, strat, app, end)
    ew = f["net"].mean(axis=1).to_numpy()
    out = {"SH1": sharpe_plain(ew), "SH2": sharpe_plain(ew, 0), "SH3": sharpe_plain(f["gross"].mean(axis=1).to_numpy())}
    nets = {t: net_returns(x) for t, x in s.items()}
    out["SH4"] = float(np.mean([sharpe_plain(v) for v in nets.values()]))
    out["SH5"] = float(np.median([sharpe_plain(v) for v in nets.values()]))
    out["SH6"] = float(np.mean([sharpe_plain(x["daily_gross_return"].to_numpy(float)) for x in s.values()]))
    sh7, sh8, sh13 = [], [], []
    for t, x in s.items():
        cal = calendar_factor(x.index, kr)
        mm = calendar_factor(x.index, kr - 1.5)
        p = x["position"].to_numpy(float)
        sh7.append(sharpe_excess_ch4(nets[t], p, cal))
        sh8.append(sharpe_unified(nets[t] + (1 - np.abs(p)) * cal, cal))
        sh13.append(sharpe_unified(nets[t] + (1 - np.abs(p)) * mm, mm))
    out.update(SH7=float(np.mean(sh7)), SH8=float(np.mean(sh8)), SH13=float(np.mean(sh13)))
    idx = f["net"].index
    cal, mm = calendar_factor(idx, kr), calendar_factor(idx, kr - 1.5)
    ex = f["expo"].mean(axis=1).to_numpy()
    out["SH9"] = sharpe_excess_ch4(ew, ex, cal)
    out["SH10"] = sharpe_unified(ew + (1 - ex) * cal, cal)
    out["SH11"] = sharpe_unified(ew + (1 - ex) * mm, mm)
    out["SH14"] = sharpe_excess_ch4(ew, ex, mm)
    out["SH12"] = float(_ty(s)["sharpe"].mean())
    mmf = (kr.reindex(idx, method="ffill").to_numpy(float) - 1.5) / 100 / 365
    out["SH15"] = sharpe_plain(ew + (1 - ex) * mmf)
    out["SH16"] = sharpe_plain(ew_frame(s, 0.004)["net"].mean(axis=1).to_numpy())
    return out


def other_defs(pos, strat, app, end) -> dict[str, float]:
    s, f = _pt(pos, strat, app, end)
    ew = f["net"].mean(axis=1).to_numpy()
    ty = _ty(s)
    out = {"RET1": ew.mean() * BPY * 100,
           "RET2": float(np.mean([net_returns(x).mean() * BPY * 100 for x in s.values()])),
           "RET3": ((np.prod(1 + ew)) ** (BPY / len(ew)) - 1) * 100, "RET4": float(ty["ret"].mean()),
           "RET5": f["gross"].mean(axis=1).mean() * BPY * 100}
    out["EXP1"] = float(np.mean([x["position"].abs().mean() for x in s.values()]) * 100)
    out["EXP2"] = float(np.mean(np.concatenate([x["position"].abs().to_numpy() for x in s.values()])) * 100)
    out["EXP3"] = float(ty["expo"].mean())
    out["TR1"], out["TR2"] = float(ty["tpy"].mean()), float(ty["ntr"].mean())
    for key, flip in (("3", False), ("4", True)):
        tr_all, tpy = [], []
        for x in s.values():
            r = net_returns(x)
            t = trades(x["position"].to_numpy(float), r, flip)
            tr_all += t
            tpy.append(len(t) / (len(x) / BPY))
        out["TR" + key] = float(np.mean(tpy))
        out["WR" + ("2" if key == "3" else "3")] = sum(v > 0 for v in tr_all) / max(len(tr_all), 1) * 100
    out["WR1"] = float(ty["win"].mean())
    out["DD1"], out["DD2"] = max_dd_cumprod(ew) * 100, max_dd_cumsum(ew) * 100
    d3 = [max_dd_cumsum(net_returns(x)) * 100 for x in s.values()]
    d6 = [max_dd_cumprod(net_returns(x)) * 100 for x in s.values()]
    out.update(DD3=float(np.mean(d3)), DD4=float(min(d3)), DD5=float(ty["dd"].mean()),
               DD6=float(np.mean(d6)), DD7=float(min(d6)), DD8=float(ty["dd"].min()))
    return out


def corr_defs(pos, end) -> dict[str, float]:
    """Корреляция S3–S4, A. C1 — v4_data_43.py:108-143 (EW net, объединение дат, пропуск = 0)."""
    f3 = _pt(pos, "S3_Donchian", "A", end)[1]
    f4 = _pt(pos, "S4_Supertrend", "A", end)[1]
    a, b = f3["net"].mean(axis=1), f4["net"].mean(axis=1)
    both = pd.DataFrame({"a": a, "b": b}).sort_index().fillna(0.0)
    gross = pd.DataFrame({"a": f3["gross"].mean(axis=1), "b": f4["gross"].mean(axis=1)}).fillna(0.0)
    pp = pd.DataFrame({"a": f3["pos"].mean(axis=1), "b": f4["pos"].mean(axis=1)}).fillna(0.0)
    return {"C1": both["a"].corr(both["b"]), "C2": gross["a"].corr(gross["b"]), "C3_позиции": pp["a"].corr(pp["b"])}
