"""T1: ворота К0 (G-К0a…c, карточка разд. 6.1). K0F — scope full, режим diss; K0 — scope dev."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t1 import engine, runner

ROOT = engine.ROOT
PRINT = {1: 0.5241, 5: 0.7958, 22: 0.9608}
SAVED = ROOT / "moex_volatility/data/predictions/walk_forward/har_h{h}_annual.parquet"
BY_YEAR = ROOT / "docs/otchety/gl3v/audit/A1_qlike_by_year.csv"
CFG0: dict = {}


def full_gate() -> dict:
    """G-К0a (D1 2017–2025 до 4 знаков) и G-К0b (прогнозы против сохранённых, отн. откл.)."""
    res = {}
    for h in runner.H3:
        fr = runner.run("T1-C1-K0F", CFG0, h, "full", "repro")
        L = evalq.align({"k0": engine.for_eval(fr)})
        d1 = float(evalq.d1(L, ["k0"]).iloc[0])
        sv = pd.read_parquet(str(SAVED).format(h=h))
        sv = sv[sv["year"] <= 2025][["date", "ticker", "rv_pred"]].copy()
        sv["date"] = pd.to_datetime(sv["date"])
        m = fr.merge(sv, on=["date", "ticker"])
        rel = float(np.abs(m["f"] / m["rv_pred"] - 1).max())
        res[h] = {"d1": d1, "print": PRINT[h], "ok_a": round(d1, 4) == PRINT[h], "max_rel": rel, "n_m": len(m),
                  "ok_b": rel <= 1e-9}
    return res


def dev_gate() -> dict:
    """G-К0c: годовые QLIKE 2017–2020 К0 (dev) против A1_qlike_by_year до 6 знаков; 2021 — разность числом."""
    a1 = pd.read_csv(BY_YEAR)
    a1 = a1[a1["model"] == "HAR-J"].set_index(["h", "year"])["qlike"]
    res = {}
    for h in runner.H3:
        fr = runner.run("T1-C1-K0", CFG0, h, "dev", "select")
        L = evalq.align({"k0": engine.for_eval(fr)})
        by = evalq.by_year(L, ["k0"])["k0"]
        res[h] = {int(y): (float(by[y]), float(a1[(h, y)])) for y in range(2017, 2022)}
    return res


def main() -> int:
    fg, dg = full_gate(), dev_gate()
    ok = True
    for h, r in fg.items():
        print(f"K0F h={h}: D1={r['d1']:.6f} печать {r['print']} a={r['ok_a']} max_rel={r['max_rel']:.2e} n={r['n_m']} b={r['ok_b']}")
        ok &= r["ok_a"] and r["ok_b"]
    for h, r in dg.items():
        for y, (a, b) in r.items():
            tag = "ok" if abs(a - b) < 5e-7 else ("2021:обрезка" if y == 2021 else "ОШИБКА")
            print(f"K0 dev h={h} {y}: {a:.6f} A1 {b:.6f} diff={a - b:+.2e} {tag}")
            ok &= tag != "ОШИБКА"
    print("GATE", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
