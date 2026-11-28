"""Р4-V2 п.3: согласованность TAB_ITOG_3.8.csv / 3.9.csv / 3.8_63.csv (общие ключи, одна версия) и 57,02 на 39 488 строках."""
import numpy as np, pandas as pd
T = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/TAB/"
a = pd.read_csv(T + "TAB_ITOG_3.8.csv"); b = pd.read_csv(T + "TAB_ITOG_3.8_63.csv"); c = pd.read_csv(T + "TAB_ITOG_3.9.csv")
print("3.8.csv строк", len(a), "; n уникальные", a.n.unique(), "; столбцы", list(a.columns))
# сопоставление: строка вида 'RMSE (×10⁴) HAR-J', столбец 'h = 1 день'
mp = {"QLIKE": "QLIKE (М17)", "RMSE (×10⁴)": "RMSE ×10⁴", "MAE (×10⁴)": "MAE ×10⁴"}
bad = 0; miss = 0
for _, r in a.iterrows():
    met, mod = r["строка"].split(" ", 1) if not r["строка"].startswith(("RMSE", "MAE")) else (r["строка"].rsplit(" ", 1)[0].rsplit(" ", 1)[0] if False else None, None)
    s = r["строка"]
    for k in mp:
        if s.startswith(k):
            met = mp[k]; mod = s[len(k) + 1:]
    mod = {"Гибридная": "Гибрид"}.get(mod, mod)
    h = int(r["столбец"].split("=")[1].split()[0])
    ref = b[(b.модель == mod) & (b.h == h) & (b.метрика == met)]
    if len(ref) != 1:
        miss += 1; continue
    v = ref.значение.iloc[0]
    if pd.isna(v) and pd.isna(r["итоговый"]):
        continue
    if pd.isna(v) != pd.isna(r["итоговый"]) or abs(float(str(r["итоговый"]).replace(",", ".")) - v) > 1e-4 * max(1, abs(v)):
        bad += 1; print("РАСХ", s, r["столбец"], r["итоговый"], v)
print("3.8.csv против 63: несопоставлено", miss, "расхождений", bad)
print(c[["строка", "столбец", "итоговый", "n"]].to_string())
for _, r in c.iterrows():
    h = int(r["строка"].split("=")[1]); v = b[(b.модель == "HAR-J") & (b.h == h) & (b.метрика == "QLIKE (М17)")].значение.iloc[0]
    print("3.9 H=%d: итоговый %s vs 63: %s" % (h, r["итоговый"], v))
# 57,02 на 39 488 строках (rv>0)
P = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/moex_volatility/data/predictions/walk_forward/"
for m, h in (("har", 1), ("hybrid_adaptive", 1), ("har", 5)):
    d = pd.read_parquet(P + f"{m}_h{h}_annual.parquet"); d["date"] = pd.to_datetime(d.date)
    d = d[(d.date >= "2017-01-01") & (d.date <= "2025-12-31") & (d.rv_actual > 0)]; e = d.rv_actual - d.rv_pred
    print(m, h, "rv>0: n", len(d), "RMSE", 1e4 * np.sqrt((e ** 2).mean()), "MAE", 1e4 * e.abs().mean())
