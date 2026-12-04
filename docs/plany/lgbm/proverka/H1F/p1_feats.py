"""G1: vol20, vol60 на полной панели (date ≤ 2026-02-27, предикат date < 2026-03-02 при чтении) своим кодом; сверка с dev-файлом автора FEATURES.parquet."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/H1F")
import numpy as np
import pandas as pd

import pc

panel = pc.read_panel()
print("панель: строк", len(panel), "бумаг", panel["ticker"].nunique(), "даты", panel["date"].min().date(), panel["date"].max().date())
F = pc.vol_feats(panel)
F.to_parquet(pc.SCR / "mine_vol_full.parquet")
for k in ("vol20", "vol60"):
    print(k, "NaN:", int(F[k].isna().sum()), "из", len(F))

a = pd.read_parquet("data/regen/gl3v_lgbm/h1a/FEATURES.parquet", filters=[("date", "<", pd.Timestamp("2022-01-01"))])
a["date"] = pd.to_datetime(a["date"])
print("файл автора (dev): строк", len(a), "столбцы", a.columns.tolist(), "max date", a["date"].max().date())
m = a.merge(F, on=["date", "ticker"], how="left", suffixes=("_a", "_m"), validate="one_to_one")
ok = True
for k in ("vol20", "vol60"):
    na, nm = m[f"{k}_a"].isna(), m[f"{k}_m"].isna()
    both = ~na & ~nm
    d = float(np.abs(m.loc[both, f"{k}_a"] - m.loc[both, f"{k}_m"]).max())
    same_nan = bool((na == nm).all())
    print(f"{k}: строк с обоими числами {int(both.sum())}, max abs Δ = {d:.3e}, NaN в тех же строках: {same_nan} (NaN автора {int(na.sum())}, моих {int(nm.sum())})")
    ok &= d <= 1e-9 and same_nan
print("G1", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
