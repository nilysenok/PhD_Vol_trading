"""Р4-V2 п.4: согласованность TAB_ITOG_3.5.csv (12:26) с T2019.csv (13:08, после Р4-T2019b)."""
import pandas as pd
T = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/TAB/"
a = pd.read_csv(T + "TAB_ITOG_3.5.csv"); t = pd.read_csv(T + "T2019/T2019.csv")
print(list(a.columns))
t = t[t.id.notna()].copy()
t["h"] = t.h.astype(int)
bad = 0
for _, r in a.iterrows():
    mod = r["строка"];
    if mod in ("Гибрид", "первое место") or pd.isna(r["итоговый"]):
        continue
    h = int(str(r["столбец"]).split("=")[1])
    try:
        fin = float(r["итоговый"])
    except ValueError:
        continue
    sub = t[(t.model == mod) & (t.h == h)]
    cand = sub[~sub.version.str.startswith("справочно")]
    ex = sub[sub.version.str.startswith("справочно") | sub.version.eq("точная")]
    ok = len(cand) == 1 and abs(cand.qlike_pool.iloc[0] - fin) < 1e-4
    ok2 = True
    if not pd.isna(r["исправленный"]) and len(ex):
        ok2 = abs(ex.qlike_pool.iloc[0] - float(r["исправленный"])) < 1e-4
    if not (ok and ok2):
        bad += 1; print("РАСХ", mod, h, "3.5 итог/испр:", r["итоговый"], r["исправленный"], "| T2019:", sub[["version", "qlike_pool"]].values.tolist())
print("расхождений 3.5 vs T2019:", bad)
