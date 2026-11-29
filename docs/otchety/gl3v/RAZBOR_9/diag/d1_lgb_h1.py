"""RAZBOR_9 diag d1: LightGBM h1 (итог цикла 2 на dev, `T3c2.F2`, K1p в ряду) — потолки по состоянию.

Вопрос: есть ли у LightGBM h1 на dev запас ≥ 1 % (порог R2 (а)) в части, зависящей от состояния
(условный член Йенсена, недопрогноз после шока, выход за диапазон обучения), — то есть в том, что
меняют цель QLIKE в обучении (QO) или монотонность (MON), но не постоянный уровень (потолки уровня
0,15 / 0,93 / 3,5 % уже в `T3/RAZBOR_8.md` разд. 4).

Все множители и наклоны подогнаны на самой группе dev — **потолки, не прогнозы**; выбор по ним не делается.
Запуск: python3 docs/otchety/gl3v/RAZBOR_9/diag/d1_lgb_h1.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common_diag import REGEN, daily_rv_dev, m17, oracle_mult_gain, qlike, save


def linear_ceiling(df: pd.DataFrame, group: list[str]) -> float:
    """Потолок пересчёта ln F → a + b ln F в каждой группе (b по сетке, a — QLIKE-оптимум при b)."""
    out = []
    for _, g in df.groupby(group):
        lf, y = np.log(g["f"].to_numpy()), g["y"].to_numpy()
        best = None
        for b in np.arange(0.5, 1.505, 0.01):
            a = np.log(np.mean(y * np.exp(-b * lf)))
            q = qlike(y, np.exp(a + b * lf))
            if best is None or q.mean() < best[0]:
                best = (q.mean(), q)
        gg = g[["ticker"]].copy()
        gg["q"] = best[1]
        out.append(gg)
    return m17(pd.concat(out))


def main() -> int:
    s = pd.read_parquet(REGEN / "T3/T3c2.F2.h1.s0.parquet")
    s["date"] = pd.to_datetime(s["date"])
    rv = daily_rv_dev()
    # t⁺ и проверка, что столбец rv ряда — цель RV дня t+1
    rv["tp"] = rv.groupby("ticker")["date"].shift(-1)
    rv["y_next"] = rv.groupby("ticker")["rv"].shift(-1)
    x = s.merge(rv[["date", "ticker", "rv", "rv_m0", "tp", "y_next"]].rename(columns={"rv": "rv_t"}),
                on=["date", "ticker"], how="left", validate="one_to_one")
    same = float(np.mean(np.isclose(x["rv"], x["y_next"], rtol=1e-9, atol=0)))
    x = x[x["tp"] <= pd.Timestamp("2021-12-31")].copy()
    x["y"] = x["rv"]
    x["q"] = qlike(x["y"], x["f"])
    x["e"] = np.log(x["y"] / x["f"])
    x["year"] = x["date"].dt.year
    base = m17(x)
    print(f"строк {len(x)}; доля rv ряда = RV дня t+1: {same:.4f}; М17 dev базы {base:.4f}")

    # состояния (PIT, день t)
    x["s"] = np.log(x["rv_t"] / x["rv_m0"])
    x["s_q"] = pd.qcut(x["s"], 5, labels=False)
    x["jump"] = (x["rv_t"] > 2 * x["rv_m0"]).astype(int)
    # выход за диапазон обучения: ln rv_t выше максимума RV бумаги по датам ≤ 31.12.(Y−1)
    mx = {}
    for (t, y), _ in x.groupby(["ticker", "year"]):
        h = rv[(rv["ticker"] == t) & (rv["date"] <= pd.Timestamp(f"{y - 1}-12-31"))]["rv"]
        mx[(t, y)] = float(h.max())
    x["oor"] = [int(r > mx[(t, y)]) for r, t, y in zip(x["rv_t"], x["ticker"], x["year"])]
    x["lf_q"] = x.groupby("ticker")["f"].transform(lambda v: pd.qcut(np.log(v), 5, labels=False))

    rows = []
    def add(name, val):
        rows.append({"потолок": name, "М17": val, "выигрыш_%": 100 * (base - val) / base})
    add("база (без пересчёта)", base)
    x["one"] = 0
    add("общий множитель", oracle_mult_gain(x, ["one"]))
    add("множитель по году", oracle_mult_gain(x, ["year"]))
    add("множитель бумага × год", oracle_mult_gain(x, ["ticker", "year"]))
    add("множитель по квинтилю шока s = ln(rv_t/rv_m0)", oracle_mult_gain(x, ["s_q"]))
    add("множитель по квинтилю уровня ln F бумаги", oracle_mult_gain(x, ["lf_q"]))
    add("множитель по флагу скачка rv_t > 2·rv_m0", oracle_mult_gain(x, ["jump"]))
    add("множитель по флагу выхода за диапазон", oracle_mult_gain(x, ["oor"]))
    add("множитель шок × уровень (25 групп)", oracle_mult_gain(x, ["s_q", "lf_q"]))
    add("линейный пересчёт по бумаге", linear_ceiling(x, ["ticker"]))
    add("линейный пересчёт по квинтилю шока", linear_ceiling(x, ["s_q"]))
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    save(tab, "d1_lgb_h1_ceilings.csv")

    grp = []
    tot = x["q"].sum()
    for k, g in [("s_q", None), ("jump", None), ("oor", None)]:
        for v, gg in x.groupby(k):
            grp.append({"состояние": k, "значение": v, "доля строк": len(gg) / len(x),
                        "доля потерь": gg["q"].sum() / tot, "средний QLIKE": gg["q"].mean(),
                        "среднее e": gg["e"].mean(), "mean(y/F)": (gg["y"] / gg["f"]).mean()})
    g = pd.DataFrame(grp)
    print(g.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    save(g, "d1_lgb_h1_states.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
