"""G4: PIT 2022–2025 (и 2017–2021). Часть A: признаки vol20 / vol60 строки d на панели, усечённой на d (чтение date < d+1), побитно против полной.
Часть B: переобучение шага Y на панели, усечённой на T (чтение date < T): матрица X, y, прогнозы теста (цепочка, TR), ES-прогнозы — побитно против полного прогона.
Аргументы: A | B. Часть B возобновляется по файлам в scratch."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/H1F")
import json
import pickle

import numpy as np
import pandas as pd

import pc

part = sys.argv[1]
F_full = pd.read_parquet(pc.SCR / "mine_vol_full.parquet")
F_full["date"] = pd.to_datetime(F_full["date"])

if part == "A":
    after = ["2022-02-25", "2022-03-24", "2022-03-25", "2022-03-28", "2022-03-29", "2022-03-30", "2022-03-31", "2022-04-01", "2022-04-04", "2022-04-05", "2022-06-15"]
    sat = ["2025-03-01", "2025-03-02", "2025-03-15", "2025-03-29", "2025-04-05", "2025-04-12", "2025-06-14", "2025-09-20", "2025-11-08", "2025-12-27"]
    gen = [f"{Y}-{m}-17" for Y in pc.YEARS for m in ("02", "07", "11")]
    P = pc.read_panel()
    have = set(P["date"].dt.strftime("%Y-%m-%d"))
    dates = []
    for s in after + sat + gen:
        d = pd.Timestamp(s)
        while d.strftime("%Y-%m-%d") not in have:  # ближайшая сессия вперёд, если даты нет в панели
            d += pd.Timedelta(days=1)
        if d not in dates:
            dates.append(d)
    bad, rows, mism = 0, 0, []
    for d in dates:
        Pt = pc.read_panel(d + pd.Timedelta(days=1))
        assert Pt["date"].max() == d
        Ft = pc.vol_feats(Pt)
        a = Ft[Ft["date"] == d].set_index("ticker")[["vol20", "vol60"]].sort_index()
        b = F_full[F_full["date"] == d].set_index("ticker")[["vol20", "vol60"]].sort_index()
        same = a.index.equals(b.index) and np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True)
        rows += len(a)
        if not same:
            bad += 1
            mism.append(str(d.date()))
    nsat = sum(d.dayofweek >= 5 for d in dates if d.year == 2025)
    print(f"A: дат {len(dates)} (из них 2022 после остановки: {sum(1 for d in dates if pd.Timestamp('2022-03-24') <= d <= pd.Timestamp('2022-04-05'))}; выходных сессий 2025: {nsat}), строк-бумаг {rows}, дат с расхождением {bad} {mism}")
    print("G4A", "OK" if bad == 0 and len(dates) >= 30 else "FAIL")
    sys.exit(0 if bad == 0 and len(dates) >= 30 else 1)

# --- часть B
TRUNC = {Y: [pd.Timestamp(f"{Y}-02-15"), pd.Timestamp(f"{Y}-09-15")] for Y in pc.YEARS}
TRUNC[2022] = [pd.Timestamp("2022-03-31"), pd.Timestamp("2022-09-15")]   # после остановки торгов 28.02–23.03: возобновление 24.03
TRUNC[2025] = [pd.Timestamp("2025-04-15"), pd.Timestamp("2025-12-20")]   # с субботними / воскресными сессиями
full_inp, _ = pc.inputs()
prF, XF = full_inp[0], full_inp[1]
spF = pc.spec_full()
fullrun = {(s, Y): pickle.load(open(pc.step_paths("honest", s, Y), "rb")) for s in pc.SEEDS for Y in pc.YEARS}
out_path = pc.SCR / "pit_B.json"
res = json.loads(out_path.read_text()) if out_path.exists() else {}
import time
t0 = time.time()
for Y in pc.YEARS:
    for k, T in enumerate(TRUNC[Y]):
        key = f"{Y}.{k}"
        if key in res:
            continue
        if time.time() - t0 > 450:
            break
        inp, calls = pc.inputs(T)
        pr, X = inp[0], inp[1]
        assert max(pr["date"].max(), pr["tp"].max()) < T
        F = pc.vol_feats(pc.read_panel(T))
        X2 = np.hstack([X, pc.attach(pr, F)])
        # матрица и цель: те же ключи — те же значения
        kk = pr[["date", "ticker"]].merge(prF[["date", "ticker"]].reset_index().rename(columns={"index": "i"}), on=["date", "ticker"], how="left", validate="one_to_one")
        assert kk["i"].notna().all()
        ix = kk["i"].to_numpy(int)
        FF = pc.vol_feats(pc.read_panel())  # полная (честная) — для 2 колонок признаков
        X2F = np.hstack([XF, pc.attach(prF, FF)])
        mat_same = np.array_equal(X2, X2F[ix], equal_nan=True) and np.array_equal(pr["y"].to_numpy(), prF["y"].to_numpy()[ix]) and (pr["tp"].to_numpy() == prF["tp"].to_numpy()[ix]).all()
        row = {"T": str(T.date()), "n_pairs": len(pr), "matrix_same": bool(mat_same), "seeds": {}}
        for s in pc.SEEDS:
            r = pc.run_step(inp, X2, spF, s, Y)
            f = fullrun[(s, Y)]
            d = {}
            for part_name, sub in (("chain", "chain"), ("tr", "tr")):
                a, b = r[sub]["test"], f[sub]["test"]
                m = a.merge(b, on=["date", "ticker"], suffixes=("_t", "_f"), validate="one_to_one")
                d[part_name] = {"n": len(m), "dates": int(m["date"].nunique()), "max_dln": float(np.abs(np.log(m["f_t"]) - np.log(m["f_f"])).max()),
                                "bad": int((m["f_t"].to_numpy() != m["f_f"].to_numpy()).sum()), "trees_same": r[sub]["meta"]["n_trees"] == f[sub]["meta"]["n_trees"]}
                a, b = r[sub]["es"], f[sub]["es"]
                m = a.merge(b, on=["date", "ticker"], suffixes=("_t", "_f"), validate="one_to_one")
                d[part_name]["es_n"] = len(m)
                d[part_name]["es_bad"] = int((m["f_es_t"].to_numpy() != m["f_es_f"].to_numpy()).sum())
            row["seeds"][str(s)] = d
        res[key] = row
        out_path.write_text(json.dumps(res, indent=1))
        print(key, "T", row["T"], "матрица совпала:", mat_same, "| s42 цепочка n", row["seeds"]["42"]["chain"]["n"], "bad", row["seeds"]["42"]["chain"]["bad"], flush=True)
tot = len(pc.YEARS) * 2
print(f"B: готово {len(res)} из {tot}")
if len(res) == tot:
    bad = sum(v["seeds"][s][p]["bad"] + v["seeds"][s][p]["es_bad"] for v in res.values() for s in v["seeds"] for p in ("chain", "tr"))
    n = sum(v["seeds"][s][p]["n"] for v in res.values() for s in v["seeds"] for p in ("chain", "tr"))
    mats = all(v["matrix_same"] for v in res.values())
    trees = all(v["seeds"][s][p]["trees_same"] for v in res.values() for s in v["seeds"] for p in ("chain", "tr"))
    print(f"B: сравнено прогнозов {n}, расхождений (побитно) {bad}, матрицы совпали: {mats}, число деревьев совпало: {trees}")
    ok = bad == 0 and mats and trees
    print("G4B", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)
sys.exit(2)
