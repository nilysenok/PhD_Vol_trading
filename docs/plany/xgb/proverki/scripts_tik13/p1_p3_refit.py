"""Пункты 1 и 3: опора (МНК) и переобучение 6 ячеек T12_13_a. Запуск: OMP_NUM_THREADS=1 python3 p1_p3_refit.py -> VT13_REFIT.csv"""
import numpy as np, pandas as pd
from v13_lib import *

CELLS6 = [("AFLT", 1, 2017), ("SBER", 1, 2022), ("LKOH", 5, 2019), ("IRAO", 5, 2022), ("MTLR", 22, 2017), ("VTBR", 22, 2019)]
df = panel()
# свои цели против сохранённых в снимке (контроль входа)
snap = pd.read_parquet(MAT, columns=["date", "ticker", "y1", "tp1", "y5", "tp5", "y22", "tp22"])
snap["date"] = pd.to_datetime(snap["date"])
mm = df.merge(snap, on=["date", "ticker"], suffixes=("", "_s"), validate="one_to_one")
for h in (1, 5, 22):
    bad = int(((mm[f"y{h}"].fillna(-1) != mm[f"y{h}_s"].fillna(-1)) | (mm[f"tp{h}"].fillna(pd.Timestamp(0)) != pd.to_datetime(mm[f"tp{h}_s"]).fillna(pd.Timestamp(0)))).sum())
    print(f"цели h{h}: мои и снимка расходятся в {bad} строках из {len(mm)}")
G34 = setka("SETKA_T5.csv")
rows = []
for t, h, Y in CELLS6:
    q, js = stored("T12_13_a", t, h, Y)
    d, rv, y = prep(df, t, h)
    tr, va, fin, te = windows(d, h, Y)
    # (1) опора: коэффициенты и ограничение по данным
    cf, nf = har_fit(d, y, fin)
    ct, nt = har_fit(d, y, tr)
    dcf = float(np.abs(cf - np.array(js["har_final"])).max())
    dct = float(np.abs(ct - np.array(js["har_tune"])).max())
    dfb = max(abs(float(np.mean(y[fin])) - js["fallback_final"]), abs(float(np.mean(y[tr])) - js["fallback_tune"]))
    tmax_fin = d.loc[fin, f"tp{h}"].max()
    dmax_fin = d.loc[fin, "date"].max()
    tmax_tune = d.loc[tr, f"tp{h}"].max()
    assert tmax_fin < j1(Y) and tmax_tune < j1(Y - 1)
    # (3) переобучение, режим base_margin и режим «цель-остаток»
    out = {}
    for mode in ("margin", "resid"):
        r = refit_cell(df, t, h, Y, G34, js["point"], js["n_estimators"], mode=mode)
        assert (r["d"].loc[r["te"], "date"].to_numpy() == pd.to_datetime(q["date"]).to_numpy()).all()
        out[mode] = (float(np.abs(r["yhat"] - q["yhat"].to_numpy()).max()), abs(r["s2_tr"] - js["s2_tr"]), abs(r["s2_val"] - js["s2_val"]))
    r = refit_cell(df, t, h, Y, G34, js["point"], js["n_estimators"])
    # форма T2c35 = exp(yhat + 0.35 s2_tr)
    f_mine = np.exp(r["yhat"] + 0.35 * r["s2_tr"])
    f_auth = np.exp(q["yhat"].to_numpy() + 0.35 * js["s2_tr"])
    # обучающие строки не из своей бумаги/не из будущего; строки без цели не в обучении
    n_unusable = int((~(np.isfinite(d.loc[fin, HAR].to_numpy(float)).all(1) & (d.loc[fin, HAR].to_numpy(float) > 0).all(1))).sum())
    rows.append(dict(ticker=t, h=h, Y=Y, point=js["point"], n=js["n_estimators"], n_fin_rows=int(fin.sum()), n_har_rows=nf, n_unusable_fin=n_unusable,
                     max_tp_fin=str(tmax_fin)[:10], max_date_fin=str(dmax_fin)[:10], max_tp_tune=str(tmax_tune)[:10],
                     d_coef_final=dcf, d_coef_tune=dct, d_fallback=dfb,
                     d_yhat_margin=out["margin"][0], d_s2tr_margin=out["margin"][1], d_s2val_margin=out["margin"][2],
                     d_yhat_resid=out["resid"][0], d_s2tr_resid=out["resid"][1],
                     d_T2c35=float(np.abs(f_mine - f_auth).max() / np.abs(f_auth).max()), n_test=int(te.sum()), n_stored=len(q)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("VT13_REFIT.csv", index=False)
