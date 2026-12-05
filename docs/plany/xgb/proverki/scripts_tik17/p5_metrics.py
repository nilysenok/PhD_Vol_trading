"""Пункт 5: метрики (T12_17o, T2p) из сохранённых прогнозов своим кодом и сверка с csv автора -> V17_METRIKI.csv, V17_SVERKA.csv.
Шесть отклонений от целей и односторонняя мера B; числа автора из задания проверки сверяются отдельно (EXPECT).
Запуск: python3 -W ignore p5_metrics.py"""
import numpy as np, pandas as pd
from lib17 import *
from loss17 import *

ST = "T12_17o"
AD = DOC / "svodka"
mine, chk, per = [], [], {}
for h in (1, 5, 22):
    d = load(ST, h)
    chk.append(dict(h=h, rows=len(d), dup=int(d.duplicated(["ticker", "date"]).sum()), max_tdate=str(d["tdate"].max())[:10], max_date=str(d["date"].max())[:10],
                    year_ne_anchor=int((d["date"].dt.year != d["anchor"]).sum()), rv_le0=int((d["rv"] <= 0).sum()), n_tickers=d["ticker"].nunique(),
                    nan_yhat=int(d["yhat"].isna().sum()), nan_s2=int(d["s2_tr"].isna().sum()), after_2025=int((d["tdate"] > pd.Timestamp("2025-12-31")).sum())))
    L = losses(d)
    for w, S in wins(L).items():
        T = S.groupby("ticker")["L"].mean()
        assert len(T) == 17
        per[(h, w)] = T
        mine.append((h, "M17_" + w, T.mean()))
        mine.append((h, "M16_bez_IRAO_" + w, T.drop("IRAO").mean()))
        if w == "full":
            mine.append((h, "D1_full", S.groupby("year")["L"].mean().mean()))
            for t in TK:
                mine.append((h, f"bumaga_full_{t}", T[t]))
            for y in range(2017, 2026):
                mine.append((h, f"god_{y}", S[S["year"] == y].groupby("ticker")["L"].mean().mean()))
        if w == "2019":
            for t in TK:
                mine.append((h, f"bumaga_2019_{t}", T[t]))
M = pd.DataFrame(mine, columns=["h", "metrika", "moe"])
M.to_csv("V17_METRIKI.csv", index=False)
print(pd.DataFrame(chk).to_string())
G = lambda h, m: float(M[(M.h == h) & (M.metrika == m)]["moe"].iloc[0])

res = []
a = pd.read_csv(DOC / "krug_5/STUPENI.csv", sep=";", dtype=str)
a = a[(a["stupen"] == ST) & (a["forma"] == "T2p")].iloc[0]
for h in (1, 5, 22):
    for m_my in ("M17_dev", "M17_full", "M17_2019", "D1_full", "M16_bez_IRAO_full", "M16_bez_IRAO_2019"):
        v = G(h, m_my)
        res.append(("STUPENI", f"h{h}_{m_my}", v, num(a[f"h{h}_{m_my}"]), abs(round(v, 4) - num(a[f"h{h}_{m_my}"]))))
    for w, tg in (("full", TGT_FULL), ("2019", TGT_2019)):
        v = (G(h, f"M17_{w}") / tg[h] - 1) * 100
        res.append(("STUPENI", f"h{h}_otkl_{w}_pct", v, num(a[f"h{h}_otkl_{w}_pct"]), abs(round(v, 2) - num(a[f"h{h}_otkl_{w}_pct"]))))
        res.append(("STUPENI", f"h{h}_vklad_{w}_pct", max(0.0, v), num(a[f"h{h}_vklad_{w}_pct"]), abs(round(max(0.0, v), 2) - num(a[f"h{h}_vklad_{w}_pct"]))))
B = max(max(0.0, (G(h, f"M17_{w}") / tg[h] - 1) * 100) for h in (1, 5, 22) for w, tg in (("full", TGT_FULL), ("2019", TGT_2019)))
res.append(("STUPENI", "B_pct", B, num(a["B_pct"]), abs(round(B, 2) - num(a["B_pct"]))))
va = pd.read_csv(AD / "VSE_PARY.csv", sep=";", dtype=str)
va = va[(va["stupen"] == ST) & (va["forma"] == "T2p")].iloc[0]
for h in (1, 5, 22):
    for w, tg in (("full", TGT_FULL), ("2019", TGT_2019)):
        v = (G(h, f"M17_{w}") / tg[h] - 1) * 100
        res.append(("VSE_PARY", f"h{h}_otkl_{w}_pct", v, num(va[f"h{h}_otkl_{w}_pct"]), abs(round(v, 2) - num(va[f"h{h}_otkl_{w}_pct"]))))
res.append(("VSE_PARY", "B_pct", B, num(va["B_pct"]), abs(round(B, 2) - num(va["B_pct"]))))
print("B (односторонняя) моя:", round(B, 4), "; отклонения:", {f"h{h}_{w}": round((G(h, f"M17_{w}") / tg[h] - 1) * 100, 2) for h in (1, 5, 22) for w, tg in (("full", TGT_FULL), ("2019", TGT_2019))})

tk = pd.read_csv(AD / "TIKERY.csv", sep=";", dtype=str)
tk = tk[(tk["kartina"] == "A") & (tk["stupen"] == ST) & (tk["forma"] == "T2p")]
c2019 = [c for c in tk.columns if c.startswith("qlike_2019")][0]
for _, r in tk.iterrows():
    h, t = int(r["h"]), r["tiker"]
    for w, col in (("full", "qlike_full"), ("2019", c2019)):
        v = G(h, f"bumaga_{w}_{t}")
        res.append(("TIKERY", f"h{h}_{t}_{w}", v, num(r[col]), abs(round(v, 4) - num(r[col]))))
pg = pd.read_csv(AD / "PO_GODAM.csv", sep=";", dtype=str)
pg = pg[(pg["kartina"] == "A") & (pg["stupen"] == ST) & (pg["forma"] == "T2p")]
for _, r in pg.iterrows():
    v = G(int(r["h"]), f"god_{int(r['god'])}")
    res.append(("PO_GODAM", f"h{r['h']}_{r['god']}", v, num(r["M17_goda"]), abs(round(v, 4) - num(r["M17_goda"]))))
vy = pd.read_csv(AD / "VYBOR.csv", sep=";", dtype=str)
vy = vy[(vy["kartina"] == "A") & (vy["stupen"] == ST) & (vy["forma"] == "T2p")]
for _, r in vy.iterrows():
    h = int(r["h"])
    for m in ("M17_dev", "M17_full", "M17_2019", "D1_full", "M16_bez_IRAO_full", "M16_bez_IRAO_2019"):
        v = G(h, m)
        res.append(("VYBOR_A", f"h{h}_{m}", v, num(r[m]), abs(round(v, 4) - num(r[m]))))
R_ = pd.DataFrame(res, columns=["csv", "metrika", "moe", "avtor", "raz_posle_okrugl"])
R_.to_csv("V17_SVERKA.csv", index=False)
print(R_.groupby("csv").agg(n=("moe", "size"), bad=("raz_posle_okrugl", lambda s: int((s > 1e-9).sum())), max_raz=("raz_posle_okrugl", "max")).to_string())
print(R_[R_["raz_posle_okrugl"] > 1e-9].to_string())

# числа из задания проверки (автор): отклонения и B
EXP = {(1, "full"): (0.3919, 0.49), (1, "2019"): (0.2724, 0.90), (5, "full"): (0.7249, -22.05), (5, "2019"): (0.3870, 0.52), (22, "full"): (0.9476, -13.86), (22, "2019"): (0.4535, -1.20)}
ok = 0
for (h, w), (m17, dev) in EXP.items():
    tg = (TGT_FULL if w == "full" else TGT_2019)[h]
    v = G(h, f"M17_{w}")
    good = round(v, 4) == m17 and round((v / tg - 1) * 100, 2) == dev
    ok += good
    print(f"h{h} {w}: моё M17 {v:.6f} -> {round(v, 4)} (автор {m17}); откл. {(v / tg - 1) * 100:+.4f} % (автор {dev:+.2f}) {'совпало' if good else 'РАСХОЖДЕНИЕ'}")
print("числа из задания совпали:", ok, "из 6; B =", round(B, 4), "(автор 0,90)")
