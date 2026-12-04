#!/usr/bin/env python3
"""L4: восстановление позиций подхода B печати (wf_positions_B.parquet) из позиций A и файла прогнозов.

ВАЖНО: это эмпирическое восстановление, а не найденный исходный код. Генератор файла в репозитории
не установлен (docs/plany/diap/L4_OTCHET.md). Форма найдена по самому файлу:
    B[t] = A[t] * f[t],   f[t] = exp(-GAMMA * (EWM_SPAN(ln sigma_h5)[t] - median(ln sigma_h5, 2022-2025)))
    (общий для всех стратегий на (дата, бумага); GAMMA = 0.5, SPAN = 5, min_periods=1).
Медиана берётся по всему тестовому периоду 2022-2025 — это заглядывание вперёд, воспроизведено как есть
(Д2/point-in-time этим не выполняются). Параметры под числа печати не подгонялись: GAMMA и SPAN
определены по структуре f, не по Шарпу.
python3 scripts/diap/l4_b_pechat.py [--prognozy vpred.parquet]   # сверка с wf_positions_B.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_yadro as Y  # noqa: E402

GAMMA = 0.5
SPAN = 5
REF_FROM, REF_TO = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31")
TOL = 1e-3  # допуск совпадения позиции (эмпирическая форма, не побитово)
VPRED = Y.STR / "data/vpred_aligned.parquet"
TABLES = Y.ROOT / "docs/plany/diap/tables"


def mnozhitel(vpred):
    """f на (date, ticker); NaN прогноза → f = 1 (счётчик nan_f в sverka_b)."""
    v = vpred[["date", "ticker", "sigma_h5"]].sort_values(["ticker", "date"]).copy()
    v["date"] = pd.to_datetime(v["date"])
    v["ls"] = np.log(v["sigma_h5"].where(v["sigma_h5"] > 0))
    v["e"] = v.groupby("ticker")["ls"].transform(lambda x: x.ewm(span=SPAN, min_periods=1).mean())
    inside = (v["date"] >= REF_FROM) & (v["date"] <= REF_TO)
    ref = v[inside].groupby("ticker")["ls"].median()
    v["f"] = np.exp(-GAMMA * (v["e"] - v["ticker"].map(ref)))
    return v[["date", "ticker", "f"]]


def vosstanovit_B(pos_a, vpred):
    """pos_a: date, ticker, strategy, position, daily_gross_return (A). Возвращает B той же формы + колонка f."""
    f = mnozhitel(vpred)
    d = pos_a.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.merge(f, on=["date", "ticker"], how="left")
    d["nan_f"] = d["f"].isna()
    d["f"] = d["f"].fillna(1.0)
    d["position"] = d["position"] * d["f"]
    d["daily_gross_return"] = d["daily_gross_return"] * d["f"]
    return d


def sverit_B(b_new, b_file):
    """Доля совпавших позиций (|Δ| ≤ TOL) по стратегиям: все дни и дни с позицией A; макс. |Δ|."""
    m = b_new.merge(b_file, on=["date", "ticker", "strategy"], suffixes=("_n", "_f"), how="outer", indicator=True)
    rows = []
    for st in ("S5", "S6"):
        g = m[m["strategy"] == st]
        both = g[g["_merge"] == "both"]
        diff = (both["position_n"] - both["position_f"]).abs()
        nz = both["position_f"] != 0
        rows.append({"strategy": st, "dnej": len(g), "tolko_v_odnom": int((g["_merge"] != "both").sum()),
                     "dolya_vse_dni": round(float((diff <= TOL).mean()), 6),
                     "dolya_dni_s_poziciej": round(float((diff[nz] <= TOL).mean()), 6),
                     "dolya_dni_s_poziciej_1e-2": round(float((diff[nz] <= 1e-2).mean()), 6),
                     "max_abs_diff": round(float(diff.max()), 6), "dnej_s_poziciej": int(nz.sum())})
    return pd.DataFrame(rows)


def sharpe_B(d, rf):
    """Шарп (определение печати, равные веса) по позициям d (date, ticker, position, daily_gross_return)."""
    dd = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    return Y.metrics(Y.portfolio_ew(dd, rf))["sharpe"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prognozy", type=Path, default=VPRED)
    a = ap.parse_args(argv)
    vp = pd.read_parquet(a.prognozy)
    pa = pd.read_parquet(Y.STR / "walkforward/wf_positions_A.parquet")
    pb = pd.read_parquet(Y.STR / "walkforward/wf_positions_B.parquet")
    for t in (pa, pb):
        t["date"] = pd.to_datetime(t["date"])
    bn = vosstanovit_B(pa, vp)
    s = sverit_B(bn, pb)
    rf = Y.load_rf_stored()
    out = []
    for st in ("S5", "S6"):
        sub = lambda x: x[x["strategy"] == st][["date", "ticker", "position", "daily_gross_return"]]  # noqa: E731
        out.append({"strategy": st, "sharpe_B_file": round(sharpe_B(sub(pb), rf), 3),
                    "sharpe_B_vosstanovlen": round(sharpe_B(sub(bn), rf), 3),
                    "sharpe_A": round(sharpe_B(sub(pa), rf), 3)})
    s = s.merge(pd.DataFrame(out), on="strategy")
    TABLES.mkdir(parents=True, exist_ok=True)
    s.to_csv(TABLES / "l4_sverka_B.csv", index=False)
    print(s.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
