"""Пункт 2: пол 1-го процентиля, границы v0 и коэффициенты опоры T12_18gp12.
(а) 6 ячеек (AFLT h1 2017, LSRG h1 2019, IRAO h5 2022, SBER h22 2025, LSRG h22 2022, IRAO h1 2025): пол (итог, настройка), границы v0, коэффициенты (6), число строк регрессии, fallback,
    число строк валидации / прогноза вне границ — против json автора; макс. t⁺ обучающих строк; шум с 1 января Y не меняет величины итога, с 1 января Y−1 — величины настройки (побитно);
    контроль (шум внутри обучающей области итога) — меняет; чувствительность: иные определения (пол по цели t+h / по всем строкам бумаги / без пола в цели / процентиль 5; границы по всем строкам;
    границы без нижней стороны) дают иные коэффициенты, чем сохранённые;
(б) все 459 ячеек: то же без шума.
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p2_pol.py -> V18_POL6.csv, V18_POL_ALL.csv"""
import numpy as np, pandas as pd
from lib18 import *

ST = "T12_18gp12"
CELLS6 = [("AFLT", 1, 2017), ("LSRG", 1, 2019), ("IRAO", 5, 2022), ("SBER", 22, 2025), ("LSRG", 22, 2022), ("IRAO", 1, 2025)]


def quant(df, t, h, Y, floor_fn=lambda d, m, rv, h: floor_of(d[m]), bounds_fn=lambda d, m: bounds_of(d[m]), tgt_floor=True):
    d, rv, y = prep(df, t, h)
    tr, va, fin, te = windows(d, h, Y)
    out = {}
    for nm, m in (("fin", fin), ("tune", tr)):
        fl = floor_fn(d, m, rv, h)
        co = None
        X, ok = design18(d[m], fl)
        if ok.sum() >= MIN_ROWS:
            yt = y[m]
            if tgt_floor and fl is not None:
                yt = np.maximum(yt, np.log(fl + EPS))
            co = np.linalg.solve(X[ok].T @ X[ok], X[ok].T @ yt[ok])
        out[nm] = dict(floor=fl, bounds=bounds_fn(d, m), coef=co, n=int(ok.sum()))
    return d, y, rv, (tr, va, fin, te), out


f_d0 = lambda d, m, rv, h: floor_of(d[m])
b_tr = lambda d, m: bounds_of(d[m])


def n_out(d, m, b):
    v = d.loc[m, "v0"].to_numpy(float)
    return int(((v < b[0]) | (v > b[1])).sum())


def cmp(q, js, d, masks):
    tr, va, fin, te = masks
    f, t_ = q["fin"], q["tune"]
    dc = max(float(np.abs(f["coef"] - np.array(js["har_final"])).max()), float(np.abs(t_["coef"] - np.array(js["har_tune"])).max()))
    db = max(abs(a - b) for a, b in zip(list(f["bounds"]) + list(t_["bounds"]), js["v0_bounds_final"] + js["v0_bounds_tune"]))
    return dict(d_coef=dc, d_floor=max(abs(f["floor"] - js["floor_final"]), abs(t_["floor"] - js["floor_tune"])), d_bounds=db,
                n_ok=int(f["n"] == js["n_fit_final"] and t_["n"] == js["n_fit_tune"]),
                clip_ok=int(n_out(d, va, t_["bounds"]) == js["n_clip_val"] and n_out(d, te, f["bounds"]) == js["n_clip_test"]),
                n_clip_val=js["n_clip_val"], n_clip_test=js["n_clip_test"])


df = panel()
G34 = setka()
rows = []
alts = {  # название -> (floor_fn, bounds_fn, tgt_floor)
    "floor_po_celi_tplus_h": (lambda d, m, rv, h: float(np.quantile(rv[m][np.isfinite(rv[m])], 0.01)), b_tr, True),
    "floor_po_vsem_strokam_bumagi": (lambda d, m, rv, h: float(np.quantile(d["d0"].to_numpy(float)[np.isfinite(d["d0"].to_numpy(float))], 0.01)), b_tr, True),
    "floor_bez_pola_v_celi": (f_d0, b_tr, False),
    "floor_pct5": (lambda d, m, rv, h: float(np.quantile(d.loc[m, "d0"].to_numpy(float), 0.05)), b_tr, True),
    "bounds_po_vsem_strokam": (f_d0, lambda d, m: bounds_of(d), True)}
for t, h, Y in CELLS6:
    q, js = stored(ST, t, h, Y)
    d, y, rv, masks, Q = quant(df, t, h, Y)
    tr, va, fin, te = masks
    rec = dict(ticker=t, h=h, Y=Y, floor_fin=Q["fin"]["floor"], floor_tune=Q["tune"]["floor"], v0min_fin=Q["fin"]["bounds"][0], v0max_fin=Q["fin"]["bounds"][1],
               max_tp_fin=str(d.loc[fin, f"tp{h}"].max())[:10], max_tp_tune=str(d.loc[tr, f"tp{h}"].max())[:10], first_test=str(d.loc[te, "date"].min())[:10],
               tp_ok=int(d.loc[fin, f"tp{h}"].max() < j1(Y) and d.loc[tr, f"tp{h}"].max() < j1(Y - 1)),
               d_fb=max(abs(float(np.mean(y[fin])) - js["fallback_final"]), abs(float(np.mean(y[tr])) - js["fallback_tune"])), **cmp(Q, js, d, masks))
    # шум: с 1 января Y (итог не меняется), с 1 января Y−1 (настройка не меняется), контроль — внутри обучающей области итога
    dp, _, _, mp, Qp = quant(panel(transform=poison_fn(j1(Y))), t, h, Y)
    dq, _, _, mq, Qq = quant(panel(transform=poison_fn(j1(Y - 1))), t, h, Y)
    dr, _, _, mr, Qr = quant(panel(transform=poison_fn(j1(Y - 1) + pd.Timedelta(days=304))), t, h, Y)
    same = lambda a, b: int(a["floor"] == b["floor"] and a["bounds"] == b["bounds"] and np.array_equal(a["coef"], b["coef"]))
    rec.update(poison_Y_final_same=same(Q["fin"], Qp["fin"]), poison_Y_tune_same=same(Q["tune"], Qp["tune"]),
               poison_Ym1_tune_same=same(Q["tune"], Qq["tune"]), control_final_changes=int(not same(Q["fin"], Qr["fin"])),
               control_floor_changes=int(Q["fin"]["floor"] != Qr["fin"]["floor"]), control_bounds_change=int(Q["fin"]["bounds"] != Qr["fin"]["bounds"]))
    for k, (ff, bf, tf) in alts.items():
        _, _, _, _, Qa = quant(df, t, h, Y, ff, bf, tf)
        rec[f"alt_{k}_max_dcoef"] = float(np.abs(Qa["fin"]["coef"] - np.array(js["har_final"])).max())
        rec[f"alt_{k}_max_dbounds"] = max(abs(a - b) for a, b in zip(Qa["fin"]["bounds"], js["v0_bounds_final"]))
    rows.append(rec)
    print({k: (round(v, 12) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
R6 = pd.DataFrame(rows)
R6.to_csv("V18_POL6.csv", index=False)
print("(а) 6 ячеек: max|Δкоэф| (итог+настройка):", R6["d_coef"].max(), "; max|Δ пола|:", R6["d_floor"].max(), "; max|Δ границ|:", R6["d_bounds"].max(), "; fallback:", R6["d_fb"].max(),
      "; n строк совпали:", int(R6["n_ok"].sum()), "; n вне границ совпали:", int(R6["clip_ok"].sum()), "; tp_ok:", int(R6["tp_ok"].sum()))
print("    шум с 1.1.Y: итог не меняется", int(R6["poison_Y_final_same"].sum()), "/ настройка не меняется", int(R6["poison_Y_tune_same"].sum()), "; шум с 1.1.Y−1: настройка не меняется", int(R6["poison_Ym1_tune_same"].sum()),
      "; контроль меняет итог", int(R6["control_final_changes"].sum()), "(пол", int(R6["control_floor_changes"].sum()), ", границы", int(R6["control_bounds_change"].sum()), ") из 6")
print("    чувствительность (мин. по 6 ячейкам max|Δкоэф| при иных определениях):", {c[4:]: float(R6[c].min()) for c in R6.columns if c.startswith("alt_")})
al = []
for h in (1, 5, 22):
    for t in TK:
        for Y in range(2017, 2026):
            js = json.loads((CELLS / ST / f"{t}_h{h}_{Y}.json").read_text())
            d, y, rv, masks, Q = quant(df, t, h, Y)
            fin = masks[2]
            al.append(dict(ticker=t, h=h, Y=Y, **cmp(Q, js, d, masks), tp_ok=int(d.loc[fin, f"tp{h}"].max() < j1(Y)),
                           fb_ok=int(abs(float(np.mean(y[fin])) - js["fallback_final"]) < 1e-12 and abs(float(np.mean(y[masks[0]])) - js["fallback_tune"]) < 1e-12)))
A = pd.DataFrame(al)
A.to_csv("V18_POL_ALL.csv", index=False)
print("(б) ячеек:", len(A), "; max|Δкоэф|:", A["d_coef"].max(), "; max|Δ пола|:", A["d_floor"].max(), "; max|Δ границ|:", A["d_bounds"].max(), "; n строк:", int(A["n_ok"].sum()), "; n вне границ:", int(A["clip_ok"].sum()),
      "; fallback:", int(A["fb_ok"].sum()), "; t⁺ < 1.1.Y:", int(A["tp_ok"].sum()), "; всего ячеек с задетыми строками прогноза:", int((A["n_clip_test"] > 0).sum()), "; сумма n_clip_test:", int(A["n_clip_test"].sum()),
      "; сумма n_clip_val:", int(A["n_clip_val"].sum()))
