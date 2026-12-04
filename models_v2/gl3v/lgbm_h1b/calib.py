"""Поправка уровня ряда TR на собственном ряде — правило (24) карточки `T3c10` (CALS: K1p, КЛ1…КЛ6b), строгий dev.

Те же функции, что у `T3c10.cal`, без чтения full: K1p — `t3.post.apply_k` (множитель шага Y из ES-остатков шага Y−1); КЛ — `kal.pit.factor` по закрытым парам (t⁺ ≤ d);
оценка и выбор — `kal.evalu` (окно dev по ключам dev-панели). Кадр: date, ticker, rv, f, tp. Выбор делается один раз по ряду из трёх зёрен (как у `T3c10.TR`), применяется к каждому зерну.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import evalu, pit
from models_v2.gl3v.t3 import post

VARIANTS = ("K1p", "KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")  # порядок простоты (= t3c10.spec.CALS)
KEYS = ["date", "ticker", "rv", "f"]
CUT_DEV = pd.Timestamp("2021-12-31")


def apply(variant: str, raw: list, es: list, factor=pit.factor) -> list:
    """Кадры (по зёрнам) с калибровкой; KL0 — исходные."""
    if variant == "KL0":
        return raw
    if variant == "K1p":
        return [post.apply_k("K1p", r, e) for r, e in zip(raw, es)]
    return [r.assign(f=r["f"].to_numpy(float) * factor(r, variant)) for r in raw]


def choose(dev: dict) -> str:
    """(24): из принятых — самая простая, если её М17 не хуже лучшей принятой более чем на 0,5 %; иначе KL0."""
    ok = {v: d for v, d in dev.items() if evalu.accepted(d)}
    if not ok:
        return "KL0"
    best = min(d["M17"] for d in ok.values())
    for v in VARIANTS:
        if v in ok and ok[v]["M17"] <= best * (1.0 + evalu.TIE / 100.0):
            return v
    return "KL0"


def rows_dev(raw: list, es: list) -> tuple:
    """(строки по вариантам на dev, выбранный вариант). Кадры с t⁺ > 31.12.2021 — отказ."""
    late = [int((r["tp"] > CUT_DEV).sum()) for r in raw]
    if any(late):
        raise AssertionError(f"в кадрах выбора есть пары с t⁺ > 31.12.2021: {late}")
    rows = [{"variant": v} | evalu.check(evalu.pair_L(raw, apply(v, raw, es)), 1, "dev") for v in VARIANTS]
    for r in rows:
        r["accepted"] = evalu.accepted(r)
    pick = choose({r["variant"]: r for r in rows})
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows, pick


def final(raw: list, es: list, pick: str) -> dict:
    """{seed: кадр date, ticker, rv, f} с выбранной поправкой (зёрна 42, 43, 44 по порядку)."""
    return {s: d[KEYS] for s, d in zip((42, 43, 44), apply(pick, raw, es))}


def _synthetic(n: int = 420) -> pd.DataFrame:
    d = pd.bdate_range("2019-01-01", periods=n + 1)
    g = np.random.default_rng(5)
    out = []
    for t in ("A", "B"):
        rv = np.exp(g.normal(-8, 0.4, n))
        out.append(pd.DataFrame({"date": d[:n], "tp": d[1:], "ticker": t, "rv": rv, "f": rv * np.exp(g.normal(0, 0.3, n))}))
    return pd.concat(out, ignore_index=True)


def pit_problems(factor=pit.factor, variants=VARIANTS[1:]) -> list:
    """Множитель строки d не зависит от пар с t⁺ > d (в том числе от собственной пары строки): правка rv этих пар множитель не меняет (№ 99–102, 142)."""
    df, bad = _synthetic(), []
    for v in variants:
        c0 = np.asarray(factor(df, v), float)
        for d in (pd.Timestamp("2019-09-02"), pd.Timestamp("2020-01-15"), pd.Timestamp("2020-06-01")):
            df2 = df.copy()
            df2.loc[df2["tp"] > d, "rv"] *= 7.0
            c1 = np.asarray(factor(df2, v), float)
            m = (df["date"] == d).to_numpy()
            if not np.array_equal(c0[m], c1[m]):
                bad.append(f"{v}: множитель даты {d.date()} зависит от пар с t⁺ > d")
    return bad
