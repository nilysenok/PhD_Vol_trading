"""Пункт 1: нет заглядывания в компонентах дня t (d0, w0, m0, sn0).
(а) свои цели и компоненты против снимка и против коэффициентов автора; (б) ln d0 и цель h1; (в) сдвиги -2…+1 против НЕЗАВИСИМОГО ряда с датами (MCFTR, data/mcftr_iss.csv).
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p1_vremya.py -> V16_VREMYA.csv, V16_SDVIG.csv, V16_KOEF1.csv"""
import numpy as np, pandas as pd
from lib16 import *

df = panel()
snap = pd.read_parquet(MAT, columns=["date", "ticker", "y1", "tp1", "y5", "tp5", "y22", "tp22", "rv_d", "rv_w", "rv_m", "close", "rv_IMOEX"],
                       filters=[("date", "<=", LAST)])
snap["date"] = pd.to_datetime(snap["date"])
mm = df.merge(snap, on=["date", "ticker"], suffixes=("", "_s"), validate="one_to_one")
rows = []
# (а1) цели: мои против снимка
for h in (1, 5, 22):
    bad = int(((mm[f"y{h}"].fillna(-1) != mm[f"y{h}_s"].fillna(-1)) | (mm[f"tp{h}"].fillna(pd.Timestamp(0)) != pd.to_datetime(mm[f"tp{h}_s"]).fillna(pd.Timestamp(0)))).sum())
    rows.append(dict(check=f"цель h{h}: моя и снимка расходятся (строк из {len(mm)})", value=bad))
# (а2) цель h1 строки t = rv строки t+1 своей бумаги; tp1 = дата строки t+1; rv_d, rv_w, rv_m строки t+1 = d0, w0, m0 строки t (проект считал лаги независимо)
n_eq_y1 = n_tp = n_rows = 0
mis = {"rv_d": 0, "rv_w": 0, "rv_m": 0}
mx = {"rv_d": 0.0, "rv_w": 0.0, "rv_m": 0.0}
for t, g in mm.groupby("ticker", sort=False):
    g = g.reset_index(drop=True)
    n_rows += len(g) - 1
    n_eq_y1 += int((g["y1_s"].iloc[:-1].to_numpy() == g["rv"].iloc[1:].to_numpy()).sum())
    n_tp += int((pd.to_datetime(g["tp1_s"]).iloc[:-1].to_numpy() == g["date"].iloc[1:].to_numpy()).sum())
    for lag, comp in (("rv_d", "d0"), ("rv_w", "w0"), ("rv_m", "m0")):
        a, b = g[lag].iloc[1:].to_numpy(float), g[comp].iloc[:-1].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        diff = np.abs(a[ok] - b[ok])
        mis[lag] += int((diff > 1e-12 * np.maximum(1, np.abs(b[ok]))).sum())
        mx[lag] = max(mx[lag], float(diff.max()))
rows.append(dict(check="пар строк (t, t+1) всех бумаг", value=n_rows))
rows.append(dict(check="y1(t) == rv(t+1) побитно (из снимка)", value=n_eq_y1))
rows.append(dict(check="tp1(t) == date(t+1)", value=n_tp))
for k in mis:
    rows.append(dict(check=f"{k}(t+1) != мой {dict(rv_d='d0', rv_w='w0', rv_m='m0')[k]}(t): строк с отн. расхождением > 1e-12 (max |Δ| {mx[k]:.2e})", value=mis[k]))
# (б) ln d0 и цель h1
cors, eqs = [], 0
for t, g in df.groupby("ticker", sort=False):
    x, y1 = g["d0"].to_numpy(float), g["y1"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y1) & (x > 0) & (y1 > 0)
    cors.append(np.corrcoef(np.log(x[ok]), np.log(y1[ok]))[0, 1])
    eqs += int((x[ok] == y1[ok]).sum())
rows.append(dict(check="corr(ln d0_t, ln RV_{t+1}) по бумагам: min", value=round(min(cors), 4)))
rows.append(dict(check="corr(ln d0_t, ln RV_{t+1}): медиана", value=round(float(np.median(cors)), 4)))
rows.append(dict(check="corr(ln d0_t, ln RV_{t+1}): max (< 1)", value=round(max(cors), 4)))
rows.append(dict(check="строк, где d0_t == RV_{t+1} точно (должно быть мало: только совпадения значений)", value=eqs))
# доли и границы
x = df["sn0"].to_numpy(float)
rows.append(dict(check="sn0 вне [0, 1]", value=int(((x < 0) | (x > 1)).sum())))
rows.append(dict(check="rsv_pos + rsv_neg > rv·(1+1e-9)", value=int((df["rsv_pos"] + df["rsv_neg"] > df["rv"] * (1 + 1e-9)).sum())))
# (в) сдвиги против MCFTR (независимый ряд с датами, 2022-01-03…): ln среднего rv по 17 бумагам дня против ln|Δln MCFTR| на позициях MCFTR
mc = pd.read_csv(R / "data/mcftr_iss.csv", parse_dates=["date"]).sort_values("date")
mc = mc[mc["date"] < LAST].reset_index(drop=True)
mc["r"] = np.log(mc["close"]).diff()
mc["lnabs"] = np.log(mc["r"].abs() + 1e-6)
d_ = df[df["date"] >= pd.Timestamp("2022-01-03")]
day = d_.groupby("date").agg(lnrv=("rv", lambda s: float(np.log(s[s > 0]).mean())), sn=("sn0", "mean"), lnd0=("d0", lambda s: float(np.log(s[s > 0]).mean())))
imo = snap[snap["date"] >= pd.Timestamp("2022-01-03")].groupby("date")["rv_IMOEX"].mean()
mc = mc.merge(day, left_on="date", right_index=True, how="inner").merge(imo.rename("imoex"), left_on="date", right_index=True, how="left")
mc["lnimo"] = np.log(mc["imoex"].where(mc["imoex"] > 0))
mc["rneg"] = -mc["r"]
sh = []
for k in (-2, -1, 0, 1):
    # корреляция признака дня t с величиной дня t+k: величина сдвигается на -k позиций
    shifted = mc["lnabs"].shift(-k)
    shifted_r = mc["r"].shift(-k)
    sh.append(dict(shift=k, corr_ln_d0_vs_ln_absMCFTR=round(mc["lnd0"].corr(shifted), 4), corr_ln_rv_IMOEX_vs_ln_absMCFTR=round(mc["lnimo"].corr(shifted), 4),
                   spearman_sn0_vs_ret_MCFTR=round(mc["sn"].corr(shifted_r, method="spearman"), 4), n=int(mc["lnd0"].notna().sum())))
S = pd.DataFrame(sh)
# сдвиг по собственной цене строки (та же строка, не независимый ряд): sn0_t против ln(close_t/close_{t-1}) на сдвиге k, ранговая
cl = df.merge(snap[["date", "ticker"]], on=["date", "ticker"])
res = []
for k in (-2, -1, 0, 1):
    v = []
    for t, g in df.groupby("ticker", sort=False):
        r = np.log(g["close"]).diff()
        v.append(g["sn0"].reset_index(drop=True).corr(r.shift(-k).reset_index(drop=True), method="spearman"))
    res.append(round(float(np.nanmean(v)), 4))
S["spearman_sn0_vs_own_ret_mean17"] = res
S.to_csv("V16_SDVIG.csv", index=False)
ac1 = float(mc["r"].corr(mc["r"].shift(-1), method="spearman"))
ac1_sn = float(mc["sn"].corr(mc["r"], method="spearman")) * ac1
print(f"контроль: автокорреляция доходности MCFTR r_t, r_t+1 (Спирмен) = {ac1:.4f}; ожидаемая «по цепочке» связь sn0_t с r_t+1 = {ac1_sn:.4f} (наблюдено {S.loc[S['shift'] == 1, 'spearman_sn0_vs_ret_MCFTR'].iloc[0]})")
print("строк снимка после 2020-06-22 (вечерняя сессия в rv):", int((df['date'] >= pd.Timestamp('2020-06-22')).sum()), "из", len(df))
pd.DataFrame(rows).to_csv("V16_VREMYA.csv", index=False)
print(pd.DataFrame(rows).to_string())
print(S.to_string())

# (а3) коэффициенты опоры автора против моих: 3 бумаги x h1, h5, h22 x якорь 2021, обе ступени
G34 = setka()
kr = []
for st in ("T12_15", "T12_16s"):
    for t in ("SBER", "LKOH", "VTBR"):
        for h in (1, 5, 22):
            q, js = stored(st, t, h, 2021)
            d, rv, y = prep(df, t, h)
            tr, va, fin, te = windows(d, h, 2021)
            cf, _ = fit_base(d, y, fin, VAR[st])
            ct, _ = fit_base(d, y, tr, VAR[st])
            kr.append(dict(stage=st, ticker=t, h=h, Y=2021, d_final=float(np.abs(cf - np.array(js["har_final"])).max()), d_tune=float(np.abs(ct - np.array(js["har_tune"])).max()),
                           n_coef=len(cf)))
K = pd.DataFrame(kr)
K.to_csv("V16_KOEF1.csv", index=False)
print(K.to_string())
print("max |Δ| коэффициентов:", float(K[["d_final", "d_tune"]].to_numpy().max()))

# matrix rv против features_all rv (какой RV в снимке: все бары или срез 18:50)
fa = pd.read_parquet(R / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"])
fa["date"] = pd.to_datetime(fa["date"])
fa = fa[fa["date"] < LAST]
z = df[["date", "ticker", "rv"]].merge(fa, on=["date", "ticker"], suffixes=("", "_fa"))
eq = np.isclose(z["rv"], z["rv_fa"], rtol=1e-9, atol=0, equal_nan=True)
print("снимок rv против features_all rv: строк", len(z), "; совпало", int(eq.sum()), "; до 22.06.2020 расхождений", int((~eq & (z["date"] < pd.Timestamp("2020-06-22"))).sum()),
      "; после", int((~eq & (z["date"] >= pd.Timestamp("2020-06-22"))).sum()))
