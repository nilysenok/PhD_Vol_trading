import sys
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12")
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import full_dm as F  # пересчёт таблицы (вывод подавлен)
import numpy as np, pandas as pd
C8 = F.C8
d = C8.raw_lnf([["T2/T2S5.S1_h1_dev_s42.parquet", "T2/T2S5.S1_h1_add_s42.parquet"]], 1, kl=True)
d = d.assign(y=d.rv)
d = d[(d.date >= C8.BEG) & (d.date <= C8.END) & (d.y > 0)]
d["q"] = F.qlike_ln(d.y.to_numpy(float), d.lnf.to_numpy(float))
b = d[["date", "ticker", "y", "q"]].reset_index(drop=True)
print("XGBoost T2S5.S1 h1: М17 мой", F.m17q(b), "манифест 0.3694518576779295")
r = F.dm(F.H[(1, "F")], b, 1)
print("HGT к XGBoost S5.S1:", {k: round(v, 6) for k, v in r.items()})
from scipy import stats
# Холм m=9 по трём точным (HAR-J FINAL, LightGBM F2f, XGBoost S5.S1): сверка с p_holm в C12_FULL.md
ps = {"HAR-J FINAL": 0.0, "LightGBM F2f": 0.000951, "XGBoost S5.S1": r["p1"]}
adj = C8.holm(np.array(list(ps.values())), 9)
print("Холм m=9:", dict(zip(ps, np.round(adj, 5))), "(автор: 0 / 0.00761 / 0.01092)")
