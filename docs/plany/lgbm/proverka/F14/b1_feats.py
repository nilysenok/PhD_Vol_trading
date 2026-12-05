"""G6: lx, lx5 (и vol20, vol60) своим кодом из баров M10 / панели на всех строках; сверка с таблицей автора H1-5.OBA.full.features.parquet.
Сохраняет в scratch mine_oba_full.parquet (все строки панели full: date, ticker, vol20, vol60, lx, lx5) и days_<бумага>.parquet (таблицы дней для b3)."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import time

import numpy as np
import pandas as pd

import bars14 as B
import pc14 as pc

t0 = time.time()
panel = pc.read_panel()
V = pc.vol_feats(panel)
F, days = B.all_feats()
for t, d in days.items():
    d.to_parquet(pc.SCR / f"days_{t}.parquet")
print(f"бары: чтений {len(B.READS)} (бумага, граница, пакетов): пакетов min {min(r[2] for r in B.READS)} max {max(r[2] for r in B.READS)}; {time.time() - t0:.0f} с", flush=True)
M = panel[["date", "ticker"]].merge(V, on=["date", "ticker"], how="left", validate="one_to_one").merge(F, on=["date", "ticker"], how="left", validate="one_to_one")
M.to_parquet(pc.SCR / "mine_oba_full.parquet")
A = pd.read_parquet(pc.AUTH.parent / "h1g/H1-5.OBA.full.features.parquet", filters=[("date", "<", pc.FWD)])
A["date"] = pd.to_datetime(A["date"])
assert A["date"].max() < pc.FWD
m = A.merge(M, on=["date", "ticker"], how="left", suffixes=("_a", "_m"), validate="one_to_one")
print(f"строк автора {len(A)}, моих (панель full, date ≤ {panel['date'].max().date()}) {len(M)}, ключи автора найдены у меня: {int(m['lx_m'].notna().sum() + m['lx_m'].isna().sum())}")
ok_all = True
rows = []
for k in ("vol20", "vol60", "lx", "lx5"):
    a, b = m[f"{k}_a"].to_numpy(float), m[f"{k}_m"].to_numpy(float)
    na, nb = np.isnan(a), np.isnan(b)
    both = ~na & ~nb
    d = np.abs(a[both] - b[both])
    same = (na == nb) & (na | (np.abs(np.where(na, 0, a) - np.where(nb, 0, b)) <= 1e-9))
    share = float(same.mean())
    print(f"{k}: строк с числом у обоих {int(both.sum())}, max |Δ| {d.max():.3e}, NaN автора {int(na.sum())} моих {int(nb.sum())}, NaN в разных строках {int((na != nb).sum())}, "
          f"доля совпадений (NaN и |Δ| ≤ 1e-9) {100 * share:.4f} %")
    rows.append({"признак": k, "строк": len(m), "доля_совпадений_%": 100 * share, "max_abs_diff": float(d.max()), "NaN_автора": int(na.sum()), "NaN_моих": int(nb.sum()), "NaN_в_разных_строках": int((na != nb).sum())})
    ok_all &= share == 1.0
pd.DataFrame(rows).to_csv("docs/plany/lgbm/proverka/F14/FEATURES_SVERKA.csv", index=False)
mm = m[m["lx_a"].isna() != m["lx_m"].isna()]
print("строки с разным NaN (первые 10):", mm[["date", "ticker", "lx_a", "lx_m"]].head(10).to_string() if len(mm) else "нет")
print("G6", "OK (100 % строк)" if ok_all else "ЕСТЬ РАСХОЖДЕНИЯ", f"{time.time() - t0:.0f} с")
sys.exit(0 if ok_all else 1)
