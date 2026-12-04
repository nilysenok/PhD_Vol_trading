"""Пункт 2: общий выбор точки Т12 по сохранённым кривым T13_5a для 27 пар (h, якорь) -> VT13_VYBOR.csv. Запуск: python3 p2_vybor.py"""
import json
import numpy as np, pandas as pd
from collections import Counter
from v13_lib import *

G34 = setka("SETKA_T5.csv")


def curves(stage, h, A):
    """{бумага: {(i,n): q}} якоря A стадии stage."""
    out = {}
    for t in TK:
        js = json.loads((CELLS / stage / f"{t}_h{h}_{A}.json").read_text())
        out[t] = {(int(i), int(n)): float(q) for i, n, q in js["qlike_val"]}
    return out


def pick(h, anchors):
    keys, means = None, []
    for A in anchors:
        c = curves("T13_5a", h, A)
        ks = sorted(next(iter(c.values())))
        assert all(sorted(m) == ks for m in c.values())
        keys = ks if keys is None else keys
        assert ks == keys
        means.append([np.mean([c[t][k] for t in TK]) for k in ks])
    sc = np.mean(np.array(means), axis=0)
    j = min(range(len(keys)), key=lambda i: (sc[i], keys[i][0], keys[i][1]))
    return keys[j], float(sc[j]), dict(zip(keys, sc))


rows, tally_pt, tally_n = [], Counter(), Counter()
for h in (1, 5, 22):
    for Y in range(2017, 2026):
        (pt, n), q, allsc = pick(h, range(2017, Y + 1))
        sel = set()
        mism_anch = 0
        for t in TK:
            js = json.loads((CELLS / "T12_13_a" / f"{t}_h{h}_{Y}.json").read_text())
            sel.add((js["point"], js["n_estimators"]))
            assert js["params"] == G34[js["point"]], "params != SETKA_T5"
            assert js["anchors"] == list(range(2017, Y + 1)), js["anchors"]
            assert abs(js["qlike_val_mean_years"] - q) < 1e-12, (js["qlike_val_mean_years"], q)
            assert (js["source"], js["common"]) == ("T13_5a", True)
        # проверки диапазонов таблицы 2.6
        p = G34[pt]
        inr = all(RANGES[k][0] <= p[k] <= RANGES[k][1] for k in GP) and RANGES["n_estimators"][0] <= n <= RANGES["n_estimators"][1]
        # контроль чувствительности: что выбралось бы при якорях до Y+1 (если Y<2025) и только по Y
        alt_pt = alt_n = None
        if Y < 2025:
            (alt_pt, alt_n), _, _ = pick(h, range(2017, Y + 2))
        (only_pt, only_n), _, _ = pick(h, [Y])
        rows.append(dict(h=h, Y=Y, my_pt=pt, my_n=n, author_pt=sorted(sel)[0][0], author_n=sorted(sel)[0][1], n_distinct_author=len(sel),
                         match=int(sel == {(pt, n)}), in_ranges=int(inr), my_score=q, alt_with_Yplus1=f"{alt_pt}/{alt_n}", only_Y=f"{only_pt}/{only_n}"))
        tally_pt[pt] += 1
        tally_n[n] += 1
d = pd.DataFrame(rows)
d.to_csv("VT13_VYBOR.csv", index=False)
print(d.to_string())
print("совпали:", int(d["match"].sum()), "из", len(d), "; внутри диапазонов:", int(d["in_ranges"].sum()))
print("точки:", dict(tally_pt), "\nn:", dict(tally_n), "\nточка 32 (самая регуляризованная):", tally_pt[32], "из 27")
print("отличие при якорях до Y+1:", int((d["alt_with_Yplus1"] != d["my_pt"].astype(str) + "/" + d["my_n"].astype(str)).sum()), "; только год Y:",
      int((d["only_Y"] != d["my_pt"].astype(str) + "/" + d["my_n"].astype(str)).sum()))
for k in sorted(set(tally_pt)):
    print("точка", k, G34[k])
