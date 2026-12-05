"""G3: T1 (пересборка 211 внешних из сырья = матрица features_pit_v3 на всех датах календаря dev) и T2 (усечение сырья по правилу Я на ≥ 40 дат)
+ мутанты (подложенные ошибки). Только dev. Допуски — GATES.md (T1 1e-9·(1+|x|), T2 1e-12·(1+|x|))."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prizn_lib as L  # noqa: E402

T1_TOL, T2_TOL = 1e-9, 1e-12


def pick_dates(cal: pd.DatetimeIndex) -> list:
    """≥ 40 дат: 14 в 2020-01-02…2020-03-31 (шаг ≈ 4 торговых дня) + 30 равномерно по 2014-11…2021-12 (без 2020 Q1) + границы (месяц-конец, понедельник)."""
    q1 = cal[(cal >= "2020-01-02") & (cal <= "2020-03-31")]
    q1 = list(q1[:: max(1, len(q1) // 14)])
    rest = cal[(cal >= "2014-11-01") & ~((cal >= "2020-01-01") & (cal <= "2020-03-31"))]
    rest = list(rest[np.linspace(0, len(rest) - 1, 30).astype(int)])
    return sorted(set(q1 + rest))


def differ(a: pd.Series, b: pd.Series, tol: float) -> pd.Series:
    both_nan = a.isna() & b.isna()
    close = (a - b).abs() <= tol * (1 + a.abs().where(a.notna(), 0))
    return ~(both_nan | close.fillna(False))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--data-root", default=str(L.R)); ap.parse_args()  # noqa: E702
    cols = [c for c in L.feature_cols() if c not in L.OWN]
    assert len(cols) == 211
    cal, raw = L.calendar(), L.load_raw()
    full = L.rebuild(cal, raw)
    assert set(full.columns) == set(cols), (set(full.columns) ^ set(cols))
    mat = L.matrix_ext(cols).reindex(cal)
    rows = []
    for c in cols:
        bad = differ(full[c], mat[c], T1_TOL)
        by_year = bad.groupby(cal.year).sum()
        rows.append({"признак": c, "T1_несовпало_дат": int(bad.sum()), "T1_дат": len(cal),
                     "T1_годы_несовпадений": ";".join(f"{y}:{int(v)}" for y, v in by_year.items() if v)})
    t1 = pd.DataFrame(rows).set_index("признак")
    dates = pick_dates(cal)
    n_q1 = sum(1 for d in dates if pd.Timestamp("2020-01-01") <= d <= pd.Timestamp("2020-03-31"))
    print(f"T1: совпало {(t1.T1_несовпало_дат == 0).sum()}/211 признаков на всех {len(cal)} датах календаря; T2: дат {len(dates)}, из них в 2020-Q1 {n_q1}", flush=True)
    t2 = {c: [] for c in cols}
    mut = {m: [] for m in ("yahoo_noshift", "idx_nocut", "macro_label")}
    mut_full = {m: L.rebuild(cal, raw, m) for m in mut}
    for d in dates:
        rt = L.truncate(raw, d)
        cc = cal[cal <= d]
        tr = L.rebuild(cc, rt).iloc[-1]
        for c in cols:
            t2[c].append(float(abs(tr[c] - full.loc[d, c])) if not (np.isnan(tr[c]) and np.isnan(full.loc[d, c])) else (0.0 if np.isnan(tr[c]) == np.isnan(full.loc[d, c]) else np.inf))
        for m in mut:
            tm = L.rebuild(cc, rt, m).iloc[-1]
            diff = [c for c in cols if not (np.isnan(tm[c]) and np.isnan(mut_full[m].loc[d, c])) and not (abs(tm[c] - mut_full[m].loc[d, c]) <= T2_TOL * (1 + abs(tm[c])))]
            mut[m].append((d, diff))
    t2d = pd.DataFrame(t2, index=dates).T
    scale = full.loc[dates].abs().T.fillna(0)
    t2bad = (t2d.values > T2_TOL * (1 + scale.values))
    t1["T2_дат"] = len(dates)
    t1["T2_несовпало_дат"] = t2bad.sum(axis=1)
    t1["T2_макс_отклонение"] = t2d.max(axis=1).values
    t1["T2_даты_несовпадений"] = [";".join(str(x.date()) for x, b in zip(dates, row) if b) for row in t2bad]
    L.OUT.mkdir(parents=True, exist_ok=True)
    t1.to_csv(L.OUT / "T1_T2_po_priznakam.csv", encoding="utf-8")
    (L.OUT / "T2_daty.txt").write_text("\n".join(str(d.date()) for d in dates))
    ms = [{"мутант": m, "дат_с_расхождением": sum(1 for _, x in v if x), "всего_дат": len(v), "признаков_в_расхождении_макс": max(len(x) for _, x in v),
           "признаки_пример": ";".join(sorted({c for _, x in v for c in x})[:6])} for m, v in mut.items()]
    pd.DataFrame(ms).to_csv(L.OUT / "T2_mutanty.csv", index=False, encoding="utf-8")
    print(f"T1 совпало: {(t1.T1_несовпало_дат == 0).sum()}/211; T2 совпало: {(t1.T2_несовпало_дат == 0).sum()}/211")
    print(pd.DataFrame(ms).to_string(index=False))
    print("T1 несовпавшие:\n", t1[t1.T1_несовпало_дат > 0][["T1_несовпало_дат", "T1_годы_несовпадений"]].to_string())
    print("T2 несовпавшие:\n", t1[t1.T2_несовпало_дат > 0][["T2_несовпало_дат", "T2_макс_отклонение", "T2_даты_несовпадений"]].to_string())


if __name__ == "__main__":
    main()
