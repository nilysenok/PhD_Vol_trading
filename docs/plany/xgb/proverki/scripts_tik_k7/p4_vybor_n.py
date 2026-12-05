"""Пункт 4: выбор числа деревьев T12_20v100 (точка 32 — единственная). Свои кривые: для каждого якоря a — одна модель (ω = 1, пул 17 бумаг, t⁺ < 1.01.(a−1), опора каждой бумаги по её tune-строкам)
на 2000 деревьев, QLIKE строк валидационного года a−1 (с t⁺ < 1.01.a) своей бумаги при n ∈ NS; для якоря Y: среднее по бумагам, равные веса якорей 2017…Y, минимум (ничья — меньшее n).
Сверка: (i) мои кривые = сохранённые кривые T20v100_5 (json), (ii) мой выбор n = n_estimators ячеек T12_20v100 всех 17 бумаг, (iii) qlike_val_mean_years; (iv) границы строк: для якоря Y в расчёт входят только
якоря ≤ Y, валидационные цели — до 31.12.(Y−1); обучающие — до 31.12.(a−2). -> VK7_N.csv, VK7_N_KRIVYE.csv. Запуск: python3 -W ignore p4_vybor_n.py"""
from libk7 import *

df = panel(cols=OWN23)
grid = setka()
p = grid[32]
rows, kr = [], []
for h in (5, 22):
    cur = {}
    for a in range(2017, 2026):
        P = pool_rows(df, h, a)
        cols = read_cols("T20v100_5", h, a)
        # границы окон: обучающие цели до 31.12.(a-2), валидация: дата в году a−1, цель до 31.12.(a−1)
        for t, c in P.items():
            tp = c["d"][f"tp{h}"]
            assert tp[c["tr"]].max() < j1(a - 1)
            assert (tp[c["va"]] < j1(a)).all() and (c["d"]["date"][c["va"]].dt.year == a - 1).all()
        X, y, bm, ow = make_pool(P, cols, "tune")
        mdl = train_pool(p, X, y, bm, np.ones(len(y)), max(NS))
        cur[a] = {}
        for t, c in P.items():
            d, va = c["d"], c["va"]
            dv = dmat(d.loc[va, cols].to_numpy(np.float32), bm=c["b_tr"][va])
            cur[a][t] = [qlike(c["rv"][va], mdl.predict(dv, iteration_range=(0, n))) for n in NS]
        # (i) сохранённые кривые
        mx = 0.0
        for t in TK:
            js = json.loads((CELLS / "T20v100_5" / f"{t}_h{h}_{a}.json").read_text())
            st = [q for _, _, q in js["qlike_val"]]
            assert [n for _, n, _ in js["qlike_val"]] == list(NS)
            mx = max(mx, float(np.max(np.abs(np.array(st) - np.array(cur[a][t])))))
            for n, q in zip(NS, cur[a][t]):
                kr.append(dict(h=h, anchor=a, ticker=t, n=n, qlike_val=q))
        rows.append(dict(h=h, anchor=a, what="curves_vs_stored", max_abs_diff=mx))
        print(h, a, "кривые: max|Δ| против сохранённых", mx, flush=True)
    for Y in range(2017, 2026):
        mean_by_year = [np.mean([np.mean([cur[a][t][k] for t in TK]) for a in range(2017, Y + 1)]) for k in range(len(NS))]
        kbest = int(np.argmin(mean_by_year))  # argmin: ничья — меньший индекс = меньшее n
        n_my = NS[kbest]
        ns_cells = {json.loads((CELLS / "T12_20v100" / f"{t}_h{h}_{Y}.json").read_text())["n_estimators"] for t in TK}
        qmy = {json.loads((CELLS / "T12_20v100" / f"{t}_h{h}_{Y}.json").read_text())["qlike_val_mean_years"] for t in TK}
        srt = sorted(mean_by_year)
        rows.append(dict(h=h, anchor=Y, what="choice", n_my=n_my, n_cells=sorted(ns_cells), qmean_my=round(float(mean_by_year[kbest]), 9), qmean_cells=sorted(qmy),
                         match=(ns_cells == {n_my}) and abs(list(qmy)[0] - mean_by_year[kbest]) < 1e-6,
                         gap_to_second=round(float(srt[1] - srt[0]), 6), n_second=NS[int(np.argsort(mean_by_year)[1])]))
        print(h, Y, "n мой", n_my, "ячейки", ns_cells, "q", round(float(mean_by_year[kbest]), 6), "зазор до второго", round(float(srt[1] - srt[0]), 6), flush=True)
V = pd.DataFrame(rows)
V.to_csv(OUT / "VK7_N.csv", index=False)
pd.DataFrame(kr).to_csv(OUT / "VK7_N_KRIVYE.csv", index=False)
print("curves max|Δ|", V[V["what"] == "curves_vs_stored"]["max_abs_diff"].max(), " choices match:", int(V[V["what"] == "choice"]["match"].astype(bool).sum()), "из", int((V["what"] == "choice").sum()))

# списки признаков: сверка с моими пересчитанными списками T18 (V18_SPISKI.csv): cols ячеек T12_20v100 = [12 отобранных] + w0 + m0
sp = pd.read_csv(R / "docs/plany/xgb/proverki/scripts_tik18/V18_SPISKI.csv")
bad = 0
for h in (5, 22):
    for Y in range(2017, 2026):
        mine = sp[(sp["h"] == h) & (sp["Y"] == Y)]["list"].iloc[0].split()
        for st in ("T12_20v100", "T20v100_5", "T19u25_src"):
            if st == "T19u25_src":
                cs = {tuple(json.loads((CELLS / "T12_18gp12" / f"{t}_h{h}_{Y}.json").read_text())["cols"]) for t in TK}
            else:
                cs = {tuple(json.loads((CELLS / st / f"{t}_h{h}_{Y}.json").read_text())["cols"]) for t in TK}
            ok = len(cs) == 1 and set(next(iter(cs))) - {"w0", "m0"} == set(mine) - {"w0", "m0"} and (Y == 2017 or set(next(iter(cs))) >= {"w0", "m0"})
            bad += (not ok)
print("списки признаков ячеек (T12_20v100, T20v100_5, источник T19u25) = моим спискам T18 (V18_SPISKI): расхождений", bad, "из", 2 * 9 * 3)
