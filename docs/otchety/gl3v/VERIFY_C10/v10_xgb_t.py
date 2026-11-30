import numpy as np
import pandas as pd

import v10_core as C
import v10_xgb as X

ff = C.frame("full")
k = ff["key"]
q, nmiss = X.xgb_s1_kl1(k)
nm = X.check_manifest()
print("строк ряда", len(q), "без t+ в ключе full", nmiss, "строк в ключе full", len(k))
m = q.merge(k[["date", "ticker"]], on=["date", "ticker"])
print("общих ключей", len(m))
t = q.groupby("ticker").q.mean().mean()
print(f"М17 full (по всем строкам ряда) {t:.12f}; манифест m17_full {nm['m17_full']:.12f}")
d = q[q.date <= "2021-12-31"]
print(f"М17 dev (даты <= 2021) {d.groupby('ticker').q.mean().mean():.12f}; манифест m17_dev {nm['m17_dev']:.12f}")
print("D1 full", q.groupby(q.date.dt.year).q.mean().mean(), nm["d1_full"], "D1 dev", d.groupby(d.date.dt.year).q.mean().mean(), nm["d1_dev"])
