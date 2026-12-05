"""Пункт 2: опора T12_17o (МНК на 1, ln d0, ln w0, ln m0, sn0, v0).
(а) 6 ячеек (AFLT h1 2017, LSRG h1 2019, SBER h5 2022, LSRG h5 2025, MTLR h22 2019, VTBR h22 2025): коэффициенты настройки и итога против сохранённых, fallback, число строк, окна t⁺;
шум с 1 января Y не меняет итог, с 1 января Y−1 — настройку (побитно); контроль — шум внутри обучающей области итога меняет;
чувствительность: иные определения v0 (без дня t; окно 21 / 23; объём дня t+1) дают коэффициенты, отличные от сохранённых (значит, совпадение различает определения);
(б) ВСЕ 459 ячеек (17 бумаг × h1/h5/h22 × якоря 2017…2025): коэффициенты итога и настройки против сохранённых;
(в) коэффициент при v0 по 17 бумагам для h1, якоря 2019 и 2025 (итоговая регрессия): знак, разброс.
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p2_opora.py -> V17_OPORA.csv, V17_OPORA_ALL.csv, V17_KOEF_V0.csv"""
import numpy as np, pandas as pd
from lib17 import *

ST = "T12_17o"
CELLS6 = [("AFLT", 1, 2017), ("LSRG", 1, 2019), ("SBER", 5, 2022), ("LSRG", 5, 2025), ("MTLR", 22, 2019), ("VTBR", 22, 2025)]
df = panel()
rows = []
alts = {"bez_dnya_t": dict(vol_include_t=False), "okno_21": dict(vol_days=21), "okno_23": dict(vol_days=23), "ob_dnya_t_plus_1": dict(vol_shift=1)}
panels_alt = {k: panel(**v) for k, v in alts.items()}
for t, h, Y in CELLS6:
    q, js = stored(ST, t, h, Y)
    d, rv, y = prep(df, t, h)
    tr, va, fin, te = windows(d, h, Y)
    cf, nf = fit_base(d, y, fin, "o")
    ct, nt = fit_base(d, y, tr, "o")
    pf = prep(panel(transform=poison_fn(j1(Y))), t, h)
    pt_ = prep(panel(transform=poison_fn(j1(Y - 1))), t, h)
    wf, wt = windows(pf[0], h, Y), windows(pt_[0], h, Y)
    cf_p, _ = fit_base(pf[0], pf[2], wf[2], "o")
    ct_p, _ = fit_base(pt_[0], pt_[2], wt[0], "o")
    ctrl, _ = fit_base(pt_[0], pt_[2], windows(pt_[0], h, Y)[2], "o")  # шум с 1 января Y-1 внутри обучающей области итога
    rec = dict(ticker=t, h=h, Y=Y, n_har_final=nf, n_har_final_author=js["n_fit_final"], n_har_tune=nt, n_har_tune_author=js["n_fit_tune"],
               d_coef_final=float(np.abs(cf - np.array(js["har_final"])).max()), d_coef_tune=float(np.abs(ct - np.array(js["har_tune"])).max()),
               d_fb=max(abs(float(np.mean(y[fin])) - js["fallback_final"]), abs(float(np.mean(y[tr])) - js["fallback_tune"])),
               max_tp_fin=str(d.loc[fin, f"tp{h}"].max())[:10], max_tp_tune=str(d.loc[tr, f"tp{h}"].max())[:10], first_test=str(d.loc[te, "date"].min())[:10],
               tp_ok=int(d.loc[fin, f"tp{h}"].max() < j1(Y) and d.loc[tr, f"tp{h}"].max() < j1(Y - 1)),
               poison_final_identical=int(np.array_equal(cf, cf_p)), poison_tune_identical=int(np.array_equal(ct, ct_p)),
               control_changes=int(not np.array_equal(cf, ctrl)), n_coef=len(cf), v0_coef_final=float(cf[5]))
    for k, pa in panels_alt.items():
        da, _, ya = prep(pa, t, h)
        ca, _ = fit_base(da, ya, windows(da, h, Y)[2], "o")
        rec[f"alt_{k}_max_dcoef"] = float(np.abs(ca - np.array(js["har_final"])).max())
    rows.append(rec)
    print(rec, flush=True)
R6 = pd.DataFrame(rows)
R6.to_csv("V17_OPORA.csv", index=False)
print("(а) max |Δ| коэффициентов:", float(R6[["d_coef_final", "d_coef_tune"]].to_numpy().max()), "; fallback:", float(R6["d_fb"].max()),
      "; n строк совпали:", int(((R6["n_har_final"] == R6["n_har_final_author"]) & (R6["n_har_tune"] == R6["n_har_tune_author"])).sum()), "из 6; tp_ok:", int(R6["tp_ok"].sum()),
      "; шум не меняет итог/настройку:", int(R6["poison_final_identical"].sum()), int(R6["poison_tune_identical"].sum()), "; контроль меняет:", int(R6["control_changes"].sum()))
print("чувствительность: min по 6 ячейкам max|Δкоэф| при иных определениях v0:", {k: float(R6[f"alt_{k}_max_dcoef"].min()) for k in alts})

# (б) все 459 ячеек
al, dev, n_bad = [], 0.0, 0
for h in (1, 5, 22):
    for t in TK:
        d, rv, y = prep(df, t, h)
        for Y in range(2017, 2026):
            js = json.loads((CELLS / ST / f"{t}_h{h}_{Y}.json").read_text())
            tr, va, fin, te = windows(d, h, Y)
            cf, nf = fit_base(d, y, fin, "o")
            ct, nt = fit_base(d, y, tr, "o")
            e = max(float(np.abs(cf - np.array(js["har_final"])).max()), float(np.abs(ct - np.array(js["har_tune"])).max()))
            ok = (nf == js["n_fit_final"] and nt == js["n_fit_tune"] and js["har_final"] is not None and abs(float(np.mean(y[fin])) - js["fallback_final"]) < 1e-12)
            al.append(dict(ticker=t, h=h, Y=Y, d_coef=e, n_ok=int(ok), v0_final=float(cf[5]), v0_tune=float(ct[5]), tp_ok=int(d.loc[fin, f"tp{h}"].max() < j1(Y))))
A = pd.DataFrame(al)
A.to_csv("V17_OPORA_ALL.csv", index=False)
print("(б) ячеек:", len(A), "; max |Δ| коэффициентов (итог+настройка):", float(A["d_coef"].max()), "; число строк/fallback совпали:", int(A["n_ok"].sum()), "; t⁺ итога < 1 января Y:", int(A["tp_ok"].sum()))

# (в) коэффициент при v0, h1, якоря 2019 и 2025
for Y in (2019, 2025):
    s = A[(A["h"] == 1) & (A["Y"] == Y)].set_index("ticker")["v0_final"]
    print(f"(в) h1 якорь {Y}: v0-коэф. итог: min {s.min():.4f} ({s.idxmin()}), медиана {s.median():.4f}, max {s.max():.4f} ({s.idxmax()}), среднее {s.mean():.4f}, ст.откл. {s.std(ddof=1):.4f}; > 0 у {int((s > 0).sum())} из 17; LSRG {s['LSRG']:.4f}")
    print("   по бумагам:", {k: round(v, 4) for k, v in s.items()})
V = A[A["h"] == 1].pivot(index="ticker", columns="Y", values="v0_final")
V.to_csv("V17_KOEF_V0.csv")
print("h1: доля (бумага, якорь) с v0-коэф. > 0:", float((A[A["h"] == 1]["v0_final"] > 0).mean()), "; по h5:", float((A[A["h"] == 5]["v0_final"] > 0).mean()), "; по h22:", float((A[A["h"] == 22]["v0_final"] > 0).mean()))
