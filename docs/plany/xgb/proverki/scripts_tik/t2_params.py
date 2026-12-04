"""Пункт 2: параметры всех готовых ячеек внутри диапазонов таблицы 2.6; SETKA.csv: 8 точек, sha, диапазоны, латинский гиперкуб.
Читаются только поля params/point/n_estimators/n_* из json (не QLIKE)."""
import json, hashlib, collections
from pathlib import Path
import numpy as np, pandas as pd
from vt_lib import R, CELLS, GP, NS

RNG = {"max_depth": (3, 8), "n_estimators": (500, 2000), "learning_rate": (0.01, 0.1), "subsample": (0.7, 0.9),
       "colsample_bytree": (0.5, 0.8), "min_child_weight": (5, 50), "reg_alpha": (0.0, 1.0), "reg_lambda": (0.0, 5.0)}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
S = pd.read_csv(R / "docs/plany/xgb/tik/SETKA.csv")
V = pd.read_csv(R / "docs/plany/xgb/tik/VHODY_SHA.csv")
out = []
out.append(("SETKA_rows", len(S)))
for n, r in V.iterrows():
    p = R / r["path"]
    out.append((f"sha_{r['name']}", "OK" if sha(p) == r["sha256"] else f"РАСХОДИТСЯ {sha(p)}"))
out.append(("SETKA_in_range", all(RNG[c][0] <= S[c].min() and S[c].max() <= RNG[c][1] for c in GP)))
# латинский гиперкуб: по одной точке в каждой из 8 равных страт (max_depth — целое, страты на 6 значений не проверяются)
for c in GP[1:]:
    lo, hi = RNG[c]
    st = sorted(int((v - lo) / (hi - lo) * 8) for v in S[c])
    out.append((f"LHS_{c}", "OK" if st == list(range(8)) else f"страты {st}"))
out.append(("max_depth_values", sorted(S["max_depth"].tolist())))
cnt, bad, tot = collections.Counter(), [], 0
npt, nn = collections.Counter(), collections.Counter()
for stage in sorted(p.name for p in CELLS.iterdir() if p.is_dir()):
    for js in sorted((CELLS / stage).glob("*.json")):
        m = json.loads(js.read_text())
        pq = js.with_suffix(".parquet")
        tot += 1
        cnt[stage] += 1
        p = m["params"]
        for c in GP:
            if not (RNG[c][0] <= p[c] <= RNG[c][1]):
                bad.append((js.name, c, p[c]))
        if m["n_estimators"] not in NS:
            bad.append((js.name, "n_estimators", m["n_estimators"]))
        row = S.iloc[m["point"]]
        if any(abs(row[c] - p[c]) > 1e-12 for c in GP):
            bad.append((js.name, "point!=SETKA", m["point"]))
        if not pq.exists():
            bad.append((js.name, "нет parquet", ""))
        if m["year"] <= 2021:
            npt[(stage, m["point"])] += 1
            nn[(stage, m["n_estimators"])] += 1
out.append(("cells_by_stage", dict(cnt)))
out.append(("cells_total", tot))
out.append(("violations", bad))
out.append(("chosen_point_dev_anchors", dict(sorted(npt.items()))))
out.append(("chosen_n_dev_anchors", dict(sorted(nn.items()))))
for k, v in out:
    print(k, v)
