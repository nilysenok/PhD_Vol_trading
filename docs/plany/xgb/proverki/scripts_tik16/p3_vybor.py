"""Пункт 3: общий выбор точки и n по сохранённым кривым T16s_5 (и T15_5) для 27 пар (h, якорь) против T12_16s (и T12_15); диапазоны таблицы 2.6.
Правило: среднее по 17 бумагам QLIKE валидации в точке (i, n), затем среднее по якорям 2017…Y с равными весами; минимум; ничья — меньшие i, n.
Запуск: python3 p3_vybor.py -> V16_VYBOR.csv"""
import json
import numpy as np, pandas as pd
from collections import Counter
from lib16 import *

G34 = setka()
bad_grid = [i for i, p in enumerate(G34) if not all(RANGES[k][0] <= p[k] <= RANGES[k][1] for k in GP)]
print("сетка SETKA_T5: точек", len(G34), "; вне диапазонов:", bad_grid, "; n из NS внутри:", all(RANGES["n_estimators"][0] <= n <= RANGES["n_estimators"][1] for n in NS))


def curves(stage, h, A):
    out = {}
    for t in TK:
        js = json.loads((CELLS / stage / f"{t}_h{h}_{A}.json").read_text())
        out[t] = {(int(i), int(n)): float(q) for i, n, q in js["qlike_val"]}
    return out


def pick(src, h, anchors):
    keys, means = None, []
    for A in anchors:
        c = curves(src, h, A)
        ks = sorted(next(iter(c.values())))
        assert all(sorted(m) == ks for m in c.values())
        keys = ks if keys is None else keys
        assert ks == keys and len(ks) == 170
        means.append([np.mean([c[t][k] for t in TK]) for k in ks])
    sc = np.mean(np.array(means), axis=0)
    j = min(range(len(keys)), key=lambda i: (sc[i], keys[i][0], keys[i][1]))
    return keys[j], float(sc[j])


rows = []
for st, src in SRC.items():
    tp_, tn_ = Counter(), Counter()
    for h in (1, 5, 22):
        for Y in range(2017, 2026):
            (pt, n), q = pick(src, h, range(2017, Y + 1))
            sel, errs = set(), []
            for t in TK:
                js = json.loads((CELLS / st / f"{t}_h{h}_{Y}.json").read_text())
                sel.add((js["point"], js["n_estimators"]))
                if js["params"] != G34[js["point"]]:
                    errs.append("params")
                if js["anchors"] != list(range(2017, Y + 1)):
                    errs.append("anchors")
                if abs(js["qlike_val_mean_years"] - q) > 1e-12:
                    errs.append("score")
                if (js["source"], js["common"]) != (src, True):
                    errs.append("source")
            p = G34[pt]
            inr = all(RANGES[k][0] <= p[k] <= RANGES[k][1] for k in GP) and RANGES["n_estimators"][0] <= n <= RANGES["n_estimators"][1]
            alt = pick(src, h, range(2017, Y + 2))[0] if Y < 2025 else None
            only = pick(src, h, [Y])[0]
            rows.append(dict(stage=st, h=h, Y=Y, my_pt=pt, my_n=n, author_pt=sorted(sel)[0][0], author_n=sorted(sel)[0][1], n_distinct_author=len(sel),
                             match=int(sel == {(pt, n)} and not errs), errs="|".join(sorted(set(errs))), in_ranges=int(inr), my_score=q,
                             alt_with_Yplus1=str(alt), only_Y=str(only)))
            tp_[pt] += 1
            tn_[n] += 1
    print(st, "точки:", dict(tp_), "n:", dict(tn_))
d = pd.DataFrame(rows)
d.to_csv("V16_VYBOR.csv", index=False)
for st in SRC:
    s = d[d["stage"] == st]
    mine = (s["my_pt"].astype(str) + "/" + s["my_n"].astype(str))
    alt_diff = int(((s["alt_with_Yplus1"] != "None") & (s["alt_with_Yplus1"] != s.apply(lambda r: str((r.my_pt, r.my_n)), axis=1))).sum())
    only_diff = int((s["only_Y"] != s.apply(lambda r: str((r.my_pt, r.my_n)), axis=1)).sum())
    print(st, "совпали:", int(s["match"].sum()), "из", len(s), "; внутри диапазонов:", int(s["in_ranges"].sum()), "; выбор изменился бы при якорях до Y+1:", alt_diff, "из 24; при одном годе Y:", only_diff, "из 27")
    print(s[["h", "Y", "my_pt", "my_n"]].pivot(index="Y", columns="h", values=["my_pt", "my_n"]).to_string())
for k in sorted(set(d["my_pt"])):
    print("точка", k, G34[k])
