"""Пункт 1: отбор 12 признаков деревьев по total_gain моделей T6_5a якоря Y−1.
(а) все 408 моделей T6_5a (якоря Ya = 2017…2024 × h1/h5/h22 × 17 бумаг) переобучены здесь: total_gain совпал с сохранённым; обучающие строки: макс. t⁺ < 1 января Ya; прогноз года Ya = сохранённому;
(б) списки 12 признаков для якорей Y = 2018…2025 (из МОЕГО total_gain; для 2018, 2019, 2022, 2025 — отдельно из сохранённых) против фактически использованных в json ячеек
    T12_18gp12 (17 бумаг × 27 пар), T18gp12_5 и T12_18g12; для 2017 — все 23;
(в) устойчивость списков по якорям (пересечение соседних якорей, число якорей на признак), зазор между 12-м и 13-м по среднему total_gain.
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p1_otbor.py -> V18_GAINS_CHECK.csv, V18_SPISKI.csv, V18_SPISKI_FAKT.csv"""
import numpy as np, pandas as pd
from lib18 import *

G34 = setka()
df = panel()
rows, mine = [], {}
for h in (1, 5, 22):
    for Ya in range(2017, 2025):
        gm = {}
        for t in TK:
            g, mtp, nr, dy = gain_model(df, t, h, Ya, G34)
            sv = saved_gains(h, Ya)[t]
            gm[t] = g
            rows.append(dict(h=h, Ya=Ya, ticker=t, n_train=nr, max_tp=str(mtp)[:10], tp_lt_jan1_Ya=int(mtp < j1(Ya)), d_yhat_T6_5a=dy,
                             max_abs_dgain=max(abs(g[c] - sv[c]) for c in OWN23), max_rel_dgain=max(abs(g[c] - sv[c]) / max(abs(sv[c]), 1e-12) for c in OWN23)))
        mine[(h, Ya)] = gm
C = pd.DataFrame(rows)
C.to_csv("V18_GAINS_CHECK.csv", index=False)
print("моделей T6_5a:", len(C), "; макс. |Δ total_gain| абсолютный:", C["max_abs_dgain"].max(), "; относительный:", C["max_rel_dgain"].max(), "; max|dŷ T6_5a|:", C["d_yhat_T6_5a"].max(),
      "; t⁺ обучения < 1 января Ya:", int(C["tp_lt_jan1_Ya"].sum()), "из", len(C), "; максимум t⁺ среди всех:", C["max_tp"].max())

sp, fk, lists = [], [], {}
for h in (1, 5, 22):
    for Y in range(2017, 2026):
        if Y == FIRST:
            sel, mean = list(OWN23), None
            sel_s = list(OWN23)
        else:
            sel, mean = select12(mine[(h, Y - 1)])
            sel_s, _ = select12(saved_gains(h, Y - 1))
        lists[(h, Y)] = sel
        used = {}
        for stg in ("T12_18gp12", "T18gp12_5", "T12_18g12", "T18g12_5"):
            for t in TK:
                js = json.loads((CELLS / stg / f"{t}_h{h}_{Y}.json").read_text())
                used.setdefault(stg, set()).add(tuple(js["cols"]))
        want = tuple(tree_cols(sel))
        okk = {stg: int(u == {want}) for stg, u in used.items()}
        gap = None
        if mean is not None:
            m = sorted(mean.values(), reverse=True)
            gap = (m[11] - m[12]) / m[11]
        sp.append(dict(h=h, Y=Y, n_cols=len(want), mine_eq_saved_gains=int(sel == sel_s), T12_18gp12_ok=okk["T12_18gp12"], T18gp12_5_ok=okk["T18gp12_5"], T12_18g12_ok=okk["T12_18g12"],
                       T18g12_5_ok=okk["T18g12_5"], rel_gap_12_13=gap, list=" ".join(sel)))
S = pd.DataFrame(sp)
S.to_csv("V18_SPISKI.csv", index=False)
print(S.drop(columns="list").to_string())
print("все совпали (мои = использованные ячейками, 27 пар, 4 ступени):", int(S[["T12_18gp12_ok", "T18gp12_5_ok", "T12_18g12_ok", "T18g12_5_ok"]].to_numpy().sum()), "из", 4 * len(S),
      "; мои = из сохранённых total_gain:", int(S["mine_eq_saved_gains"].sum()), "из", len(S))
# (в) устойчивость
for h in (1, 5, 22):
    ys = list(range(2018, 2026))
    jac = [len(set(lists[(h, a)]) & set(lists[(h, a + 1)])) for a in ys[:-1]]
    cnt = pd.Series([c for y in ys for c in lists[(h, y)]]).value_counts()
    print(f"h{h}: пересечение соседних якорей 2018→2019…2024→2025 (из 12):", jac, "; всегда (8 из 8):", sorted(cnt[cnt == 8].index), "; ни разу:", sorted(set(OWN23) - set(cnt.index)),
          "; ≤ 2 из 8:", sorted(cnt[cnt <= 2].index))
    for y in (2018, 2019, 2022, 2025):
        print(f"  h{h} Y{y}:", " ".join(lists[(h, y)]))
allc = pd.Series([c for (h, y), l in lists.items() if y > FIRST for c in l]).value_counts()
print("по всем 24 парам (h, Y ≥ 2018): число раз в списке:", dict(allc))
