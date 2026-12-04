"""L4: сквозная таблица показателей S5/S6 из выхода pereschet.py (флаг --svod).

Позиции A, C, D — из pozicii_S5S6_daily.parquet (2022–2025, как печать). B печати — восстановление
l4_b_pechat (A × f, f из тех же прогнозов; не исходный генератор); B из v4_1 — отдельной строкой B_v41.
Определения — исходных скриптов (L2): Шарп = mean(excess)·√252/std(total); схема весов «как в печати»
(S5: A W2, C/D W3, B W1; S6 — W1) и равные веса EW; показатели бумаги — среднее по 17 бумагам.
Ставка — ряд из msp_positions.parquet (ошибочный, но по нему считана печать; L2_OTCHET п. 4).
"""
import numpy as np
import pandas as pd

import l2_vesa as V
import l2_yadro as Y
import l4_b_pechat as B
from l2_metriki import PRINT_SH, SCHEME

KOLONKI = ["strategy", "podhod", "sharpe_ew", "sharpe_sxema", "sxema", "napechatano_sharpe", "sharpe_trading",
           "ann_ret_pct", "exposure_pct", "trades_yr", "max_dd_pct", "win_rate_pct", "korrel_S5_S6_A"]
STRAT = {"S5_PivotPoints": "S5", "S6_VWAP": "S6"}


def podgotovit(pos):
    """Формат выхода pereschet → date, ticker, strategy(S5/S6), approach, position, daily_gross_return, 2022–2025."""
    d = pos.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["strategy"] = d["strategy"].replace(STRAT)
    d = d[d["strategy"].isin(["S5", "S6"]) & d["date"].dt.year.isin(Y.OOS_YEARS)]
    if "tf" in d:
        d = d[d["tf"] == "daily"]
    return d[["date", "ticker", "strategy", "approach", "position", "daily_gross_return"]]


def nabor(pos, vpred):
    """Словарь (strategy, podhod) → таблица позиций. Подходы: A, B (печать), B_v41, C, D."""
    d = podgotovit(pos)
    out = {}
    for (st, ap), g in d.groupby(["strategy", "approach"]):
        out[(st, "B_v41" if ap == "B" else ap)] = g
    for st in ("S5", "S6"):
        a = d[(d["strategy"] == st) & (d["approach"] == "A")]
        out[(st, "B")] = B.vosstanovit_B(a[["date", "ticker", "strategy", "position", "daily_gross_return"]], vpred)
    return out


def stroka(st, ap, g, rf):
    g = g[["date", "ticker", "position", "daily_gross_return"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    ew = Y.portfolio_ew(g, rf)
    sch = SCHEME[st].get(ap, "W1_EW")
    pw = V.portfolio_weighted(g, rf, sch)
    t = Y.stats_table(g)
    return ({"strategy": st, "podhod": ap, "sharpe_ew": Y.metrics(ew)["sharpe"],
             "sharpe_sxema": Y.metrics(pw)["sharpe"], "sxema": sch,
             "napechatano_sharpe": PRINT_SH[st].get(ap, np.nan), "sharpe_trading": Y.metrics(ew)["sharpe_trading"],
             "ann_ret_pct": t["ann_ret_pct"].mean(), "exposure_pct": t["exposure"].mean(),
             "trades_yr": t["trades_yr"].mean(), "max_dd_pct": -t["max_dd_pct"].mean(),
             "win_rate_pct": t["win_rate"].mean(), "korrel_S5_S6_A": np.nan}, ew)


def svod(pos, vpred, rf=None):
    """Сквозная таблица по стратегиям и подходам из позиций pereschet и файла прогнозов."""
    rf = Y.load_rf_stored() if rf is None else rf
    rows, ews = [], {}
    for (st, ap), g in sorted(nabor(pos, vpred).items()):
        r, ew = stroka(st, ap, g, rf)
        rows.append(r)
        ews[(st, ap)] = ew
    t = pd.DataFrame(rows, columns=KOLONKI)
    k = float(ews[("S5", "A")]["portfolio_return"].corr(ews[("S6", "A")]["portfolio_return"]))
    t.loc[(t["strategy"] == "S5") & (t["podhod"] == "A"), "korrel_S5_S6_A"] = k
    return t.round(3)
