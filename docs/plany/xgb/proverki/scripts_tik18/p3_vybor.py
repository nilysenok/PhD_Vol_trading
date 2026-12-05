"""Пункт 3: общий выбор точки и n по сохранённым кривым T18gp12_5 для 27 пар (h, якорь) против T12_18gp12; диапазоны таблицы 2.6.
Правило: среднее по 17 бумагам QLIKE валидации в точке (i, n), затем среднее по якорям 2017…Y с равными весами; минимум; ничья — меньшие i, n.
Контроль мощности: выбор по якорям до Y+1 и по одному году Y — сколько пар изменилось. Дополнительно: зазор между лучшей и второй точкой.
Запуск: python3 p3_vybor.py -> V18_VYBOR.csv"""
import numpy as np, pandas as pd
from collections import Counter
from lib18 import *

G34 = setka()
bad_grid = [i for i, p in enumerate(G34) if not all(RANGES[k][0] <= p[k] <= RANGES[k][1] for k in GP)]
print("сетка SETKA_T5: точек", len(G34), "; вне диапазонов:", bad_grid, "; n из NS внутри:", all(RANGES["n_estimators"][0] <= n <= RANGES["n_estimators"][1] for n in NS))
ST, SRC_ = "T12_18gp12", "T18gp12_5"


def curves(h, A):
    out = {}
    for t in TK:
        js = json.loads((CELLS / SRC_ / f"{t}_h{h}_{A}.json").read_text())
        out[t] = {(int(i), int(n)): float(q) for i, n, q in js["qlike_val"]}
    return out


def pick(h, anchors):
    keys, means = None, []
    for A in anchors:
        c = curves(h, A)
        ks = sorted(next(iter(c.values())))
        assert all(sorted(m) == ks for m in c.values())
        keys = ks if keys is None else keys
        assert ks == keys and len(ks) == 170
        means.append([np.mean([c[t][k] for t in TK]) for k in ks])
    sc = np.mean(np.array(means), axis=0)
    o = sorted(range(len(keys)), key=lambda i: (sc[i], keys[i][0], keys[i][1]))
    return keys[o[0]], float(sc[o[0]]), float(sc[o[1]] - sc[o[0]])


rows, tp_, tn_ = [], Counter(), Counter()
for h in (1, 5, 22):
    for Y in range(2017, 2026):
        (pt, n), q, gap = pick(h, range(2017, Y + 1))
        sel, errs = set(), []
        for t in TK:
            js = json.loads((CELLS / ST / f"{t}_h{h}_{Y}.json").read_text())
            sel.add((js["point"], js["n_estimators"]))
            if js["params"] != G34[js["point"]]:
                errs.append("params")
            if js["anchors"] != list(range(2017, Y + 1)):
                errs.append("anchors")
            if abs(js["qlike_val_mean_years"] - q) > 1e-12:
                errs.append("score")
            if (js["source"], js["common"]) != (SRC_, True):
                errs.append("source")
        p = G34[pt]
        inr = all(RANGES[k][0] <= p[k] <= RANGES[k][1] for k in GP) and RANGES["n_estimators"][0] <= n <= RANGES["n_estimators"][1]
        alt = pick(h, range(2017, Y + 2))[0] if Y < 2025 else None
        only = pick(h, [Y])[0]
        rows.append(dict(h=h, Y=Y, my_pt=pt, my_n=n, author_pt=sorted(sel)[0][0], author_n=sorted(sel)[0][1], n_distinct_author=len(sel),
                         match=int(sel == {(pt, n)} and not errs), errs="|".join(sorted(set(errs))), in_ranges=int(inr), my_score=q, gap_to_second=gap,
                         alt_with_Yplus1=str(alt), only_Y=str(only)))
        tp_[pt] += 1
        tn_[n] += 1
d = pd.DataFrame(rows)
d.to_csv("V18_VYBOR.csv", index=False)
mine = d.apply(lambda r: str((r.my_pt, r.my_n)), axis=1)
print(ST, "совпали:", int(d["match"].sum()), "из", len(d), "; внутри диапазонов:", int(d["in_ranges"].sum()), "; точки:", dict(tp_), "; n:", dict(tn_))
print("выбор изменился бы при якорях до Y+1:", int(((d["alt_with_Yplus1"] != "None") & (d["alt_with_Yplus1"] != mine)).sum()), "из 24; при одном годе Y:", int((d["only_Y"] != mine).sum()), "из 27")
print(d[["h", "Y", "my_pt", "my_n"]].pivot(index="Y", columns="h", values=["my_pt", "my_n"]).to_string())
print("минимальный зазор до второй точки:", d["gap_to_second"].min(), "(пары:", d.loc[d["gap_to_second"].idxmin(), ["h", "Y"]].tolist(), ")")
for k in sorted(set(d["my_pt"])):
    print("точка", k, G34[k])
