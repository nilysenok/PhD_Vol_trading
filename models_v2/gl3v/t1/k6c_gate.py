"""T1: условие запуска К6c (карточка 3.2): дневной RV панели воспроизводится из M10-баров с отн. ошибкой <= 1e-9 на ВСЕХ днях,
иначе К6c — ABANDON. Только чтение; dev (даты <= 2021-12-31)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import engine

BARS = engine.ROOT / "data/iss_check/bars_10m_full"
OUT = engine.ROOT / "docs/otchety/gl3v/T1/C1/K6c_gate.csv"
TOL = 1e-9


def check() -> pd.DataFrame:
    p = data.load("dev")
    rows = []
    for t in data.TICKERS:
        a = p[p["ticker"] == t].set_index("date")["rv"]
        b = pd.read_parquet(BARS / f"{t}.parquet")
        b = b[b["begin"] <= "2021-12-31 23:59:59"]
        d = b["begin"].dt.normalize()
        rv = (np.log(b["close"]).diff() ** 2).groupby(d).sum().rename("m10")
        j = pd.concat([a, rv], axis=1, join="inner")
        rel = (j["m10"] / j["rv"] - 1).abs()
        rows.append({"ticker": t, "days": len(j), "days_panel": len(a), "share_ok": float((rel <= TOL).mean()),
                     "max_rel": float(rel.max()), "all_ok": bool((rel <= TOL).all() and len(j) == len(a))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = check()
    t.to_csv(OUT, index=False)
    print(t.round(6).to_string())
    print("K6c:", "условие выполнено" if t["all_ok"].all() else "ABANDON (условие запуска не выполнено)")
