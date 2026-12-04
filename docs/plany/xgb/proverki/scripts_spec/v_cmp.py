"""Сверка: числа автора (docs/plany/xgb/spec/*.csv) против V_*.csv проверяющего. Пишет V_SRAVNENIE.csv и печатает сводку.

Только чтение csv автора (модули автора не импортируются). Допуск «совпало»: |Δ| ≤ 5e-9 для потерь (оба считали float64),
для p и DM — 5e-9 относительно; счётчики (n, T, lag) — строго.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
SPEC = HERE.parents[1] / "spec"
MAP = {"orig": "orig", "cur": "cur", "cur_i5": "i5"}
rows: list = []


def add(item, a, m, kind="num"):
    a = float("nan") if a is None or (isinstance(a, float) and np.isnan(a)) else a
    d = abs(float(a) - float(m)) if not (pd.isna(a) or pd.isna(m)) else float("nan")
    rows.append(dict(item=item, author=a, mine=m, absdiff=d, kind=kind))


def main() -> int:
    mi = pd.read_csv(OUT / "V_ITOG.csv").set_index(["h", "ser"])
    mg = pd.read_csv(OUT / "V_GODY.csv").set_index(["h", "ser", "year"])
    mb = pd.read_csv(OUT / "V_BUMAGI.csv").set_index(["h", "ser", "ticker"])
    md = pd.read_csv(OUT / "V_DM.csv")
    mp = pd.read_csv(OUT / "V_PARA.csv")
    for _, r in pd.read_csv(SPEC / "S2_ITOG.csv").iterrows():
        k = (r.h, MAP[r.spec])
        for a, b in (("D1", "D1"), ("M17", "M17"), ("D1_strict", "D1_strict"), ("M17_strict", "M17_strict")):
            add(f"ITOG {r.spec} h{r.h} {a}", r[a], mi.loc[k, b])
        add(f"ITOG {r.spec} h{r.h} n_rows", r.n_rows, mi.loc[k, "n"], "cnt")
        add(f"ITOG {r.spec} h{r.h} n_strict", r.n_rows_strict, mi.loc[k, "n_strict"], "cnt")
    for _, r in pd.read_csv(SPEC / "S2_2019.csv").iterrows():
        if r.spec == "print_t19":
            continue
        k = (r.h, MAP[r.spec])
        add(f"2019 {r.spec} h{r.h} pool", r.pool_2019, mi.loc[k, "pool19"])
        add(f"2019 {r.spec} h{r.h} M17", r.M17_2019, mi.loc[k, "M17_19"])
    for _, r in pd.read_csv(SPEC / "S2_GODY.csv").iterrows():
        k = (r.h, MAP[r.spec], r.year)
        add(f"ГОД {r.spec} h{r.h} {r.year} pool", r.pool, mg.loc[k, "pool"])
        add(f"ГОД {r.spec} h{r.h} {r.year} M17год", r.m17_year, mg.loc[k, "m17_year"])
        add(f"ГОД {r.spec} h{r.h} {r.year} n", r.n_rows, mg.loc[k, "n"], "cnt")
    for _, r in pd.read_csv(SPEC / "S2_BUMAGI.csv").iterrows():
        add(f"БУМ h{r.h} {r.ticker} исх", r.q_orig, mb.loc[(r.h, "orig", r.ticker), "q"])
        add(f"БУМ h{r.h} {r.ticker} тек", r.q_cur, mb.loc[(r.h, "cur", r.ticker), "q"])
        add(f"БУМ h{r.h} {r.ticker} Δ%", r.delta_pct, 100 * (mb.loc[(r.h, "cur", r.ticker), "q"] / mb.loc[(r.h, "orig", r.ticker), "q"] - 1))
        if not pd.isna(r.q_cur_i5):
            add(f"БУМ h{r.h} {r.ticker} I5", r.q_cur_i5, mb.loc[(r.h, "i5", r.ticker), "q"])
    for _, r in pd.read_csv(SPEC / "S3_DM.csv").iterrows():
        if r.status != "ок":
            continue
        s = md[(md.h == r.h) & (md.ser == MAP[r.spec]) & (md.base == r.base) & (md.window == r.window)]
        assert len(s) == 1, (r.spec, r.h, r.base, r.window)
        s = s.iloc[0]
        t = f"DM {r.spec} h{r.h} {r.base} {r.window}"
        add(t + " n", r.n_rows, s.n, "cnt")
        add(t + " T", r["T"], s["T"], "cnt")
        add(t + " lag", r.lag, s.lag, "cnt")
        add(t + " M17x", r.m17_x, s.m17_a)
        add(t + " M17base", r.m17_base, s.m17_b)
        add(t + " rel%", r.rel_pct, s.rel)
        add(t + " DMhln", r.dm_hln, s.dm)
        add(t + " p1", r.p_one, s.p1)
        add(t + " p_rev", r.p_rev, s.p_rev)
        add(t + " p2", r.p_two, s.p2)
        if r.main == "да":
            add(t + " p_holm", r.p_holm, s.p_holm)
    for _, r in pd.read_csv(SPEC / "S4_PARA.csv").iterrows():
        if r.scope != "общие строки":
            continue
        s = mp[(mp.h == r.h) & (mp.cur == MAP[r.cur_spec]) & (mp.window == r.window)].iloc[0]
        t = f"PARA h{r.h} {r.cur_spec} {r.window}"
        add(t + " n", r.n_rows, s.n, "cnt")
        add(t + " M17orig", r.m17_orig, s.m17_b)
        add(t + " M17cur", r.m17_cur, s.m17_a)
        add(t + " D1orig", r.d1_orig, s.d1_b)
        add(t + " D1cur", r.d1_cur, s.d1_a)
        add(t + " rel%", r.rel_pct, s.rel)
        add(t + " DMhln", r.dm_hln, s.dm)
        add(t + " p1", r.p_one, s.p1)
        add(t + " p_rev", r.p_rev, s.p_rev)
        add(t + " p2", r.p_two, s.p2)
    # S1_D1_PECHAT: D1 печатного ряда, QLIKE печатного «теста 2019»; S1_RYAD: состав ряда
    import vlib as V
    for _, r in pd.read_csv(SPEC / "S1_D1_PECHAT.csv").iterrows():
        if r.kind.startswith("D1"):
            add(f"S1 D1 печатного h{r.h}", r.computed, mi.loc[(r.h, "orig"), "D1"])
        else:
            d = pd.read_parquet(V.ROOT / f"moex_volatility/results/final/data/predictions_test2019/xgboost_h{r.h}.parquet")
            d = d[d["rv_actual"] > 0]
            add(f"S1 QLIKE теста 2019 h{r.h}", r.computed, float(V.qlike(d["rv_actual"], d["rv_pred"]).mean()))
    for _, r in pd.read_csv(SPEC / "S1_RYAD.csv").iterrows():
        o = V.rd(V.PRINT / f"xgboost_h{r.h}_annual.parquet")
        add(f"S1 RYAD h{r.h} строк", r.n_rows, len(o), "cnt")
        add(f"S1 RYAD h{r.h} rv<=0", r.n_rv_nonpos, int((o["rv_actual"] <= 0).sum()), "cnt")
        add(f"S1 RYAD h{r.h} бумаг", r.n_tickers, o["ticker"].nunique(), "cnt")
        add(f"S1 RYAD h{r.h} дубли", r.n_dup_keys, int(o.duplicated(["date", "ticker"]).sum()), "cnt")
    # S0_Y: цель печатного ряда против цели текущих и HAR-J на общих строках (точное равенство)
    import v_core as C
    s0 = pd.read_csv(SPEC / "S0_Y.csv")
    for h in (1, 5, 22):
        B = C.build(h)
        pr = B["ser"]["orig"][0]
        others = {"cur": B["ser"]["cur"][0], "har_exact": B["base"]["exact"][0], "har_print": B["base"]["print"][0]}
        if "i5" in B["ser"]:
            others["cur_i5"] = B["ser"]["i5"][0]
        if "simple" in B["base"]:
            others["har_simple"] = B["base"]["simple"][0]
        for k, o in others.items():
            m = pr.merge(o, on=["date", "ticker"], suffixes=("_a", "_b"))
            a = s0[(s0.h == h) & (s0["compare"] == f"печатный XGBoost против {k}")].iloc[0]
            add(f"S0 y h{h} против {k}: доля точного равенства", a.share_equal, float((m["rv_a"] == m["rv_b"]).mean()))
            add(f"S0 y h{h} против {k}: n_common", a.n_common, len(m), "cnt")
            add(f"S0 y h{h} против {k}: макс. абс.", a.max_abs, float((m["rv_a"] - m["rv_b"]).abs().max()))
    R = pd.DataFrame(rows)
    R["ok"] = R["absdiff"] <= 5e-9
    R.to_csv(OUT / "V_SRAVNENIE.csv", index=False)
    print("строк сверки:", len(R), "совпало:", int(R.ok.sum()), "не совпало:", int((~R.ok).sum()), "NaN:", int(R.absdiff.isna().sum()))
    bad = R[~R.ok]
    print(bad.to_string() if len(bad) else "расхождений > 5e-9 нет")
    print("макс. |Δ|:", R.absdiff.max(), "в", R.loc[R.absdiff.idxmax(), "item"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
