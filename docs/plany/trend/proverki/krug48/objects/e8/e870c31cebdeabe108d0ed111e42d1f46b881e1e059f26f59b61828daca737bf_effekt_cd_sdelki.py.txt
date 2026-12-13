"""Л5: сделки A, отсечённые и сохранённые в C и D; месяцы и бумаги. Только чтение.

Сделка A: вход 0→±1 или смена знака, выход — переход к 0 или смене знака. Результат сделки = сумма gross-доходностей
на днях сделки − комиссия входа − комиссия выхода (в единицах позиции 1; в %, сумма логдоходностей).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import effekt_cd_lib as L

GROUPS = ("отсечена целиком", "укорочена", "сохранена")


def segments(p: np.ndarray) -> list:
    out, i, n = [], 0, len(p)
    while i < n:
        if p[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and p[j + 1] == p[i]:
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def classify(i_on: int, length: int) -> str:
    """Укороченная сделка (часть дней отсечена) отличается от целиком отсечённой."""
    if i_on == 0:
        return GROUPS[0]
    return GROUPS[2] if i_on == length else GROUPS[1]


def trade_table(fr: dict, app: str, strat: str, mut_short_as_full: bool = False) -> pd.DataFrame:
    """Все сделки A (2022–2025) с классом относительно app. mut_short_as_full — мутация для теста."""
    A, X = fr["A"]["pos"], fr[app]["pos"]
    rows = []
    for t in A.columns:
        pa, px, ra = A[t].to_numpy(float), X[t].to_numpy(float), fr["A"]["ret"][t].to_numpy(float)
        ex = L.entries(X[[t]])[:, 0]
        for i, j in segments(pa):
            sl = slice(i, j + 1)
            on = px[sl] != 0
            assert not np.any(px[sl][on] != pa[sl][on]), "позиция X противоположна A"
            cost = L.COMM * (1 + (1 if j + 1 < len(pa) else 0))
            cls = classify(int(on.sum()), j - i + 1)
            if mut_short_as_full and cls == GROUPS[1]:
                cls = GROUPS[0]
            rows.append(dict(strategy=strat, approach=app, ticker=t, entry=A.index[i], year=A.index[i].year,
                             side="long" if pa[i] > 0 else "short", days=j - i + 1, days_on=int(on.sum()),
                             group=cls, result=ra[sl].sum() - cost, kept_gross=ra[sl][on].sum(),
                             cut_gross=ra[sl][~on].sum(), x_entries=int(ex[sl].sum())))
    return pd.DataFrame(rows)


def group_table(tr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g in GROUPS + ("все",):
        for s in ("long", "short", "все"):
            x = tr[((tr.group == g) | (g == "все")) & ((tr.side == s) | (s == "все"))]
            if x.empty:
                continue
            rows.append(dict(strategy=x.strategy.iloc[0], approach=x.approach.iloc[0], group=g, side=s, n=len(x),
                             win_share=(x.result > 0).mean() * 100, mean_pct=x.result.mean() * 100,
                             sum_pct=x.result.sum() * 100, cut_part_sum_pct=x.cut_gross.sum() * 100,
                             kept_part_sum_pct=x.kept_gross.sum() * 100, mean_days=x.days.mean(),
                             x_entries_per_trade=x.x_entries.mean()))
    return pd.DataFrame(rows)


def days_table(fr: dict, app: str, strat: str) -> pd.DataFrame:
    """Дни с позицией A: отсечённые (X=0) против сохранённых (X≠0): число, доля прибыльных, средняя gross, сумма."""
    A, X, r = fr["A"]["pos"].to_numpy(float), fr[app]["pos"].to_numpy(float), fr["A"]["ret"].to_numpy(float)
    rows = []
    for name, m in (("отсечённые дни", (A != 0) & (X == 0)), ("сохранённые дни", (A != 0) & (X != 0))):
        v = r[m]
        rows.append(dict(strategy=strat, approach=app, days=name, n=int(m.sum()), win_share=(v > 0).mean() * 100,
                         mean_bp=v.mean() * 1e4, sum_pct=v.sum() * 100, sum_pct_per_year_ew=v.sum() * 100 / A.shape[1] / 4))
    return pd.DataFrame(rows)


def month_rows(strat: str, fr: dict, kr: pd.Series) -> pd.DataFrame:
    P = {a: L.portfolio(fr[a]["ret"], fr[a]["pos"], kr) for a in L.APPS}
    A, idx = fr["A"]["pos"].to_numpy(float), P["A"]["idx"]
    base = pd.DataFrame({"net": P["A"]["gross"] - P["A"]["comm"], "fdr": P["A"]["fdr"]}, index=idx)
    out = []
    for a in ("C", "D"):
        X = fr[a]["pos"].to_numpy(float)
        cutd = ((A != 0) & (X == 0))
        d = pd.DataFrame({"net_A": base.net, "net_X": P[a]["gross"] - P[a]["comm"], "fdr_d": P[a]["fdr"] - base.fdr,
                          "cut_gross": (fr["A"]["ret"].to_numpy(float) * cutd).mean(axis=1)}, index=idx)
        d["trade_d"] = d.net_X - d.net_A
        d["total_d"] = d.trade_d + d.fdr_d
        m = d.groupby(d.index.to_period("M")).sum() * 100
        m["month"] = m.index.astype(str)
        m.insert(0, "approach", a)
        m.insert(0, "strategy", strat)
        out.append(m.reset_index(drop=True))
    return pd.concat(out)


PERIODS = {"фев–мар 2022": ("2022-02", "2022-03"), "осень 2022 (сен–ноя)": ("2022-09", "2022-11"),
           "2023": ("2023-01", "2023-12"), "2024": ("2024-01", "2024-12"), "2025": ("2025-01", "2025-12")}


def top_and_periods(mr: pd.DataFrame, top: int = 10) -> tuple:
    tops, per = [], []
    for (s, a), g in mr.groupby(["strategy", "approach"]):
        g = g.assign(abs_d=g.total_d.abs()).sort_values("abs_d", ascending=False).head(top)
        tops.append(g.drop(columns="abs_d").assign(rank=range(1, len(g) + 1)))
        gg = mr[(mr.strategy == s) & (mr.approach == a)]
        for name, (lo, hi) in PERIODS.items():
            x = gg[(gg.month >= lo) & (gg.month <= hi)]
            per.append(dict(strategy=s, approach=a, period=name, months=len(x), trade_d=x.trade_d.sum(),
                            fdr_d=x.fdr_d.sum(), total_d=x.total_d.sum(), cut_gross=x.cut_gross.sum(),
                            net_A=x.net_A.sum()))
    return pd.concat(tops), pd.DataFrame(per)


def ticker_rows(strat: str, fr: dict, kr: pd.Series) -> pd.DataFrame:
    """Вклад бумаги в разность торговой доходности (чистой, годовых % пункты EW-портфеля 1/17)."""
    A = fr["A"]
    rows = []
    for a in ("C", "D"):
        dpA = np.abs(np.diff(A["pos"].to_numpy(float), axis=0, prepend=np.zeros((1, A["pos"].shape[1]))))
        dpX = np.abs(np.diff(fr[a]["pos"].to_numpy(float), axis=0, prepend=np.zeros((1, A["pos"].shape[1]))))
        nA, nX = A["ret"].to_numpy(float) - dpA * L.COMM, fr[a]["ret"].to_numpy(float) - dpX * L.COMM
        d = (nX - nA).mean(axis=0) * 252 * 100 / A["pos"].shape[1]
        cd = ((A["pos"].to_numpy(float) != 0) & (fr[a]["pos"].to_numpy(float) == 0)).sum(axis=0)
        for k, t in enumerate(A["pos"].columns):
            rows.append(dict(strategy=strat, approach=a, ticker=t, d_trading_ret_pp=d[k], cut_days=int(cd[k]),
                             rows_in_X=int((fr[a]["pos"][t] != 0).sum())))
    return pd.DataFrame(rows)
