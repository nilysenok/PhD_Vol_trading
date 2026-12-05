"""Пункт 2: опора T12_16s (МНК на 1, ln d0, ln w0, ln m0, sn0) на 6 ячейках: коэффициенты настройки и итога против сохранённых; fallback; окна (t⁺ обучающих строк < 1 января Y / Y-1);
регрессия не видит валидационный/прогнозный год: шум в rv, rsv_neg, признаках с 1 января Y (итог) и с 1 января Y-1 (настройка) не меняет коэффициенты (побитно); контроль — шум на год раньше меняет.
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p2_opora.py -> V16_OPORA.csv"""
import numpy as np, pandas as pd
from lib16 import *

CELLS6 = [("AFLT", 1, 2017), ("SBER", 1, 2022), ("LKOH", 5, 2019), ("IRAO", 5, 2025), ("MTLR", 22, 2017), ("VTBR", 22, 2019)]
ST = "T12_16s"


def poison(since):
    def tr(a):
        rng = np.random.default_rng(123)
        m = (a["date"] >= since).to_numpy()
        a = a.copy()
        for c in OWN23:
            if c in ("rv", "rsv_neg", "rsv_pos"):
                a.loc[m, c] = np.exp(rng.normal(-5, 2, m.sum()))
            else:
                v = a[c].to_numpy(float)
                a.loc[m, c] = rng.normal(0, 50 * (np.nanstd(v) or 1.0), m.sum())
        return a
    return tr


df = panel()
rows = []
for t, h, Y in CELLS6:
    q, js = stored(ST, t, h, Y)
    d, rv, y = prep(df, t, h)
    tr, va, fin, te = windows(d, h, Y)
    cf, nf = fit_base(d, y, fin, "s")
    ct, nt = fit_base(d, y, tr, "s")
    # шум: с 1 января Y (для итога) и с 1 января Y-1 (для настройки); контроль — с 1 января Y-1 для итога (внутри обучающей области итога)
    pf = prep(panel(transform=poison(j1(Y))), t, h)
    pt_ = prep(panel(transform=poison(j1(Y - 1))), t, h)
    wf, wt = windows(pf[0], h, Y), windows(pt_[0], h, Y - 0)
    cf_p, _ = fit_base(pf[0], pf[2], wf[2], "s")
    ct_p, _ = fit_base(pt_[0], pt_[2], wt[0], "s")
    ctrl, _ = fit_base(*(lambda p: (p[0], p[2], windows(p[0], h, Y)[2], "s"))(prep(panel(transform=poison(j1(Y - 1))), t, h)))
    rows.append(dict(ticker=t, h=h, Y=Y, n_fin_rows=int(fin.sum()), n_har_final=nf, n_har_final_author=js["n_fit_final"], n_har_tune=nt, n_har_tune_author=js["n_fit_tune"],
                     d_coef_final=float(np.abs(cf - np.array(js["har_final"])).max()), d_coef_tune=float(np.abs(ct - np.array(js["har_tune"])).max()),
                     d_fb=max(abs(float(np.mean(y[fin])) - js["fallback_final"]), abs(float(np.mean(y[tr])) - js["fallback_tune"])),
                     max_tp_fin=str(d.loc[fin, f"tp{h}"].max())[:10], max_tp_tune=str(d.loc[tr, f"tp{h}"].max())[:10], first_test=str(d.loc[te, "date"].min())[:10],
                     val_first=str(d.loc[va, "date"].min())[:10],
                     tp_ok=int(d.loc[fin, f"tp{h}"].max() < j1(Y) and d.loc[tr, f"tp{h}"].max() < j1(Y - 1)),
                     poison_final_identical=int(np.array_equal(cf, cf_p)), poison_tune_identical=int(np.array_equal(ct, ct_p)),
                     control_changes=int(not np.array_equal(cf, ctrl)), n_coef=len(cf)))
    print(rows[-1], flush=True)
R_ = pd.DataFrame(rows)
R_.to_csv("V16_OPORA.csv", index=False)
print("max |Δ| коэффициентов:", float(R_[["d_coef_final", "d_coef_tune"]].to_numpy().max()), "; fallback:", float(R_["d_fb"].max()),
      "; n строк регрессии совпали:", int(((R_["n_har_final"] == R_["n_har_final_author"]) & (R_["n_har_tune"] == R_["n_har_tune_author"])).sum()), "из 6",
      "; шум не меняет итог/настройку:", int(R_["poison_final_identical"].sum()), int(R_["poison_tune_identical"].sum()), "; контроль меняет:", int(R_["control_changes"].sum()))
