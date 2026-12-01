"""Р11-MAP: таблицы карты — разложение Δ(S) = 100·(L_F − L_S)/L_F гибрида F против соперника S по клеткам.

L — М17 (среднее по 17 бумагам среднего QLIKE бумаги, `common.m17`); Δ > 0 — S лучше гибрида. Вклад клетки (бумага × группа):
  c = 100/(17·L_F) · (n_клетки / n_бумаги) · (Q_F − Q_S),  Σ c по клеткам = Δ(S) (тождество, проверяет `identity`).
`BEST` — «лучший из соперников в клетке» (потолок: минимум среди соперников по клетке таблицы, выбран по тем же данным).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .frames import NAMES

BEST = "лучший в клетке (потолок)"
N_T = 17
SHOCK = (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"))
EXTRA = ((pd.Timestamp("2018-04-01"), pd.Timestamp("2018-04-30")), (pd.Timestamp("2021-12-01"), pd.Timestamp("2021-12-31")))


def masks(L: pd.DataFrame) -> dict:
    """Окна: dev целиком; основное «вне шока» (d ∈ 2020-02-01…04-30 исключены); (а) — исключение по t⁺; (б) — плюс 2018-04 и 2021-12 по d."""
    inw = lambda s, w: (s >= w[0]) & (s <= w[1])  # noqa: E731
    d, tp = L["date"], L["tp"]
    ex_b = inw(d, SHOCK) | inw(d, EXTRA[0]) | inw(d, EXTRA[1])
    return {"dev": pd.Series(True, index=L.index), "main": ~inw(d, SHOCK), "a": ~inw(tp, SHOCK), "b": ~ex_b, "shock": inw(d, SHOCK)}


def m17(L: pd.DataFrame, col: str, mask) -> float:
    """М17 столбца потерь на строках маски (17 бумаг обязательны)."""
    q = L.loc[mask].groupby("ticker")[col].mean()
    if len(q) != N_T:
        raise SystemExit(f"М17: бумаг {len(q)} из {N_T}")
    return float(q.mean())


def delta(lf: float, ls: float) -> float:
    return 100.0 * (lf - ls) / lf


def cells(L: pd.DataFrame, mask, S: str, by: list) -> pd.DataFrame:
    """Клетки (бумага × `by`): n, Q_F, Q_S, вклад в Δ(S) в процентных пунктах. Для BEST Q_S — минимум по соперникам в клетке."""
    sub = L.loc[mask]
    g = sub.groupby(["ticker", *by])
    out = pd.DataFrame({"n": g.size(), "QF": g["F"].mean()})
    if S == BEST:
        qs = g[list(NAMES)].mean()
        out["QS"], out["best"] = qs.min(axis=1), qs.idxmin(axis=1)
    else:
        out["QS"] = g[S].mean()
    nt = sub.groupby("ticker").size()
    w = out["n"].to_numpy() / nt.reindex(out.index.get_level_values("ticker")).to_numpy()
    lf = m17(L, "F", mask)
    out["contrib"] = 100.0 / (N_T * lf) * w * (out["QF"] - out["QS"]).to_numpy()
    return out.reset_index()


def total(L: pd.DataFrame, mask, S: str, by=()) -> tuple:
    """(L_F, L_S, Δ %) окна. Для BEST L_S — М17 «лучшего в клетке бумага × by» (независимо от `contrib`: взвешенное по долям строк среднее)."""
    lf = m17(L, "F", mask)
    if S == BEST:
        sub = L.loc[mask]
        q = sub.groupby(["ticker", *by])[list(NAMES)].mean().min(axis=1)
        n = sub.groupby(["ticker", *by]).size()
        ls = float((q * n / n.groupby("ticker").transform("sum")).groupby("ticker").sum().mean())
    else:
        ls = m17(L, S, mask)
    return lf, ls, delta(lf, ls)


def tick_table(h: int, L: pd.DataFrame, mask) -> pd.DataFrame:
    rows = []
    for S in (*NAMES, BEST):
        c = cells(L, mask, S, [])
        dt = total(L, mask, S)[2]
        c["delta_ticker_pct"] = [delta(a, b) for a, b in zip(c["QF"], c["QS"])]
        c = c.assign(h=h, S=S, total_delta_pct=dt)
        rows.append(c.rename(columns={"QF": "L_F", "QS": "L_S", "n": "n_rows", "contrib": "contrib_pct"}))
    cols = ["h", "S", "ticker", "n_rows", "L_F", "L_S", "delta_ticker_pct", "contrib_pct", "total_delta_pct", "best"]
    return pd.concat(rows, ignore_index=True).reindex(columns=cols)


def cell_table(h: int, L: pd.DataFrame, mask) -> pd.DataFrame:
    rows = []
    for S in (*NAMES, BEST):
        c = cells(L, mask, S, ["year"])
        c["delta_cell_pct"] = [delta(a, b) for a, b in zip(c["QF"], c["QS"])]
        rows.append(c.assign(h=h, S=S).rename(columns={"QF": "L_F", "QS": "L_S", "n": "n_rows", "contrib": "contrib_pct"}))
    cols = ["h", "S", "ticker", "year", "n_rows", "L_F", "L_S", "delta_cell_pct", "contrib_pct", "best"]
    return pd.concat(rows, ignore_index=True).reindex(columns=cols)


def year_table(h: int, L: pd.DataFrame, mask) -> pd.DataFrame:
    """По годам t⁺: Δ года как самостоятельный М17 года (delta_year_pct) и аддитивный вклад года в общую Δ (contrib_pct)."""
    rows = []
    for S in (*NAMES, BEST):
        c = cells(L, mask, S, ["year"])
        for y, g in c.groupby("year"):
            if len(g) != N_T:
                raise SystemExit(f"год {y}: бумаг {len(g)} из {N_T}")
            lf, ls = float(g["QF"].mean()), float(g["QS"].mean())
            rows.append({"h": h, "S": S, "year": int(y), "n_rows": int(g["n"].sum()), "L_F": lf, "L_S": ls, "delta_year_pct": delta(lf, ls),
                         "contrib_pct": float(g["contrib"].sum()), "total_delta_pct": total(L, mask, S, ["year"])[2]})
    return pd.DataFrame(rows)


def regime_table(h: int, L: pd.DataFrame, mask, labels: dict) -> pd.DataFrame:
    """По режимам PIT: строки пула класса (L_F, L_S — среднее по строкам класса), доля строк, вклад в общую Δ."""
    sub, rows = L.loc[mask], []
    for v, lab in labels.items():
        for S in (*NAMES, BEST):
            c = cells(L, mask, S, [v])
            for k, g in c.groupby(v):
                sel = sub[v] == k
                lf = float(sub.loc[sel, "F"].mean())
                ls = float(sub.loc[sel, S].mean()) if S != BEST else float((g["QS"] * g["n"]).sum() / g["n"].sum())
                rows.append({"h": h, "S": S, "var": v, "class": int(k), "label": lab[int(k)], "n_rows": int(sel.sum()), "share_rows": float(sel.mean()),
                             "L_F": lf, "L_S": ls, "delta_pool_pct": delta(lf, ls), "contrib_pct": float(g["contrib"].sum()), "total_delta_pct": total(L, mask, S, [v])[2]})
    return pd.DataFrame(rows)


def shock_table(h: int, L: pd.DataFrame) -> pd.DataFrame:
    """Влияние окна шока: dev целиком, основное «вне шока», (а), (б) и «только шок» — по каждому S."""
    names = {"dev": "dev целиком (с шоком)", "main": "основное: вне шока (d ∈ 2020-02-01…04-30 исключены)", "a": "(а) исключение по t⁺ в окне шока",
             "b": "(б) без шока, без 2018-04 и без 2021-12 (по d)", "shock": "только шок (d ∈ 2020-02-01…04-30)"}
    M, rows = masks(L), []
    for key, lab in names.items():
        m = M[key]
        for S in NAMES:
            lf, ls, dt = total(L, m, S)
            rows.append({"h": h, "S": S, "window": key, "label": lab, "n_dates_excluded": int(L.loc[~m, "date"].nunique()) if key != "shock" else int(L.loc[m, "date"].nunique()),
                         "n_rows_in": int(m.sum()), "n_rows_excluded": int((~m).sum()), "L_F": lf, "L_S": ls, "delta_pct": dt})
    return pd.DataFrame(rows)


def identity(h: int, L: pd.DataFrame, mask, vars_: tuple) -> float:
    """Максимум |Σ вкладов − Δ| по всем S, таблицам (бумаги, год, бумага × год, режимы)."""
    worst = 0.0
    for S in (*NAMES, BEST):
        for by in ([], ["year"], *[[v] for v in vars_]):
            worst = max(worst, abs(float(cells(L, mask, S, by)["contrib"].sum()) - total(L, mask, S, by)[2]))
    return worst
