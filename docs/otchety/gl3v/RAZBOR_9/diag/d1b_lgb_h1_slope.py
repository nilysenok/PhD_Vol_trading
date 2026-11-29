"""RAZBOR_9 diag d1b: LightGBM h1 — наклон пересчёта ln F → a + b·ln F: потолок и PIT-оценка (просмотр архитектора).

Зачем: в d1 линейный пересчёт по бумаге — самый большой потолок без уровня «бумага × год» (2,02 %).
Здесь (1) оптимальные b по бумагам и общий b (потолок); (2) PIT-версия — a, b бумаги (и общие)
по закрытым парам t⁺ ≤ d (расширяющееся окно, не меньше 250 пар), пересчёт раз в месяц;
до набора 250 пар — F без изменений. Это **раскрытый просмотр** архитектора на dev (толкование (71)):
если по нему откроется ступень, карточка обязана его назвать. Выбор по full не делается, full не читается.
Запуск: python3 docs/otchety/gl3v/RAZBOR_9/diag/d1b_lgb_h1_slope.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common_diag import REGEN, daily_rv_dev, m17, qlike, save

GRID = np.arange(0.5, 1.505, 0.01)


def fit_ab(lf: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    best = (np.inf, 0.0, 1.0)
    for b in GRID:
        a = np.log(np.mean(y * np.exp(-b * lf)))
        q = np.mean(qlike(y, np.exp(a + b * lf)))
        if q < best[0]:
            best = (q, a, b)
    return best[1], best[2]


def pit(x: pd.DataFrame, by_ticker: bool) -> np.ndarray:
    f_new = x["f"].to_numpy().copy()
    lf_all, y_all = np.log(x["f"].to_numpy()), x["y"].to_numpy()
    months = x["date"].dt.to_period("M")
    keys = x["ticker"] if by_ticker else pd.Series("all", index=x.index)
    for k in keys.unique():
        mk = (keys == k).to_numpy()
        for m in sorted(months[mk].unique()):
            rows = mk & (months == m).to_numpy()
            d0 = x.loc[rows, "date"].min()
            pool = mk & (x["tp"] <= d0).to_numpy()  # закрытые к первой дате месяца пары (t⁺ ≤ d0)
            if pool.sum() < 250:
                continue
            a, b = fit_ab(lf_all[pool], y_all[pool])
            f_new[rows] = np.exp(a + b * lf_all[rows])
    return f_new


def main() -> int:
    s = pd.read_parquet(REGEN / "T3/T3c2.F2.h1.s0.parquet")
    s["date"] = pd.to_datetime(s["date"])
    rv = daily_rv_dev()
    rv["tp"] = rv.groupby("ticker")["date"].shift(-1)  # t⁺ (h1) — следующая сессия бумаги
    s = s.merge(rv[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", validate="one_to_one")
    s = s[s["tp"] <= pd.Timestamp("2021-12-31")].sort_values(["ticker", "date"]).reset_index(drop=True)
    s["y"] = s["rv"]
    s["q"] = qlike(s["y"], s["f"])
    base = m17(s)
    rows = []
    for t, g in s.groupby("ticker"):
        a, b = fit_ab(np.log(g["f"].to_numpy()), g["y"].to_numpy())
        rows.append({"ticker": t, "a": a, "b": b})
    bt = pd.DataFrame(rows)
    a0, b0 = fit_ab(np.log(s["f"].to_numpy()), s["y"].to_numpy())
    print(f"М17 dev базы {base:.4f}; общий потолок b = {b0:.2f}; b по бумагам: min {bt.b.min():.2f}, "
          f"медиана {bt.b.median():.2f}, max {bt.b.max():.2f}")
    save(bt, "d1b_lgb_h1_b_by_ticker.csv")
    res = []
    for name, by_t in [("PIT, a и b бумаги", True), ("PIT, общие a и b", False)]:
        x = s.copy()
        x["f"] = pit(s, by_t)
        x["q"] = qlike(x["y"], x["f"])
        v = m17(x)
        yrs = {y: 100 * (m17(s[s.date.dt.year == y]) - m17(x[x.date.dt.year == y])) / m17(s[s.date.dt.year == y])
               for y in range(2017, 2022)}
        res.append({"вариант": name, "М17": v, "выигрыш_%": 100 * (base - v) / base,
                    **{f"{y}_%": yrs[y] for y in yrs}})
    r = pd.DataFrame(res)
    print(r.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    save(r, "d1b_lgb_h1_slope_pit.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
