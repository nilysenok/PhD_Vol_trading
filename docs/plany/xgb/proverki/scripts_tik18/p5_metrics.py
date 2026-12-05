"""Пункт 5: метрики T12_18gp12 во всех одиннадцати формах из сохранённых прогнозов своим кодом; сверка с csv автора -> V18_METRIKI.csv, V18_SVERKA.csv, V18_FORMY.csv.
Формы: exp (c = 0), T2a (0,5·s²-обуч), T2b (s²-вал/2), T2p (0,25), T2v (s²_в/2, s²_в — дисперсия ddof=1 остатков валидационных лет якорей 2017…Y из ostatki/, строки rv>0), T2c15/20/30/35/40/45 (c·s²-обуч).
Окна: full = даты прогноза 2017–2025; 2019; dev = даты 2017–2021 и t⁺ <= 31.12.2021. Строки rv <= 0 не входят. Запуск: python3 -W ignore p5_metrics.py"""
import numpy as np, pandas as pd
from lib18 import *

ST = "T12_18gp12"
AD = DOC / "svodka"
CF = {"exp": 0.0, "T2a": 0.5, "T2p": 0.25, "T2c15": 0.15, "T2c20": 0.20, "T2c30": 0.30, "T2c35": 0.35, "T2c40": 0.40, "T2c45": 0.45}
FORMS = ["exp", "T2a", "T2b", "T2p", "T2v", "T2c15", "T2c20", "T2c30", "T2c35", "T2c40", "T2c45"]


def s2v_map(h):
    """(бумага, якорь Y) -> дисперсия остатков валидационных лет якорей 2017…Y (ddof = 1; rv > 0)."""
    res = {}
    for t in TK:
        parts = {}
        for Y in range(2017, 2026):
            o = pd.read_parquet(CELLS.parent / "ostatki" / ST / f"{t}_h{h}_{Y}.parquet")
            o = o[o["rv"] > 0]
            parts[Y] = (o["y"].to_numpy(float) - o["yhat"].to_numpy(float))
        for Y in range(2017, 2026):
            x = np.concatenate([parts[a] for a in range(2017, Y + 1)])
            res[(t, Y)] = float(np.var(x, ddof=1))
    return res


def lossf(d, form, s2v=None):
    o = d[d["rv"] > 0].copy()
    if form == "T2b":
        sh = o["s2_val"].astype(float) / 2
    elif form == "T2v":
        sh = np.array([s2v[(t, a)] for t, a in zip(o["ticker"], o["anchor"])]) / 2
    else:
        sh = CF[form] * o["s2_tr"].astype(float)
    fc = np.clip(np.exp(o["yhat"].astype(float) + sh), EPS, None)
    r = o["rv"] / fc
    o["L"] = r - np.log(r) - 1
    o["year"] = o["date"].dt.year
    return o


mine, per, chk = [], {}, []
for h in (1, 5, 22):
    d = load(ST, h)
    chk.append(dict(h=h, rows=len(d), dup=int(d.duplicated(["ticker", "date"]).sum()), max_tdate=str(d["tdate"].max())[:10], max_date=str(d["date"].max())[:10],
                    year_ne_anchor=int((d["date"].dt.year != d["anchor"]).sum()), rv_le0=int((d["rv"] <= 0).sum()), n_tickers=d["ticker"].nunique(),
                    nan_yhat=int(d["yhat"].isna().sum()), nan_s2=int(d["s2_tr"].isna().sum()), after_2025=int((d["tdate"] > pd.Timestamp("2025-12-31")).sum())))
    s2v = s2v_map(h)
    for f in FORMS:
        L = lossf(d, f, s2v)
        for w, S in wins(L).items():
            T = S.groupby("ticker")["L"].mean()
            assert len(T) == 17
            per[(h, f, w)] = T
            mine.append((h, f, "M17_" + w, T.mean()))
            mine.append((h, f, "M16_bez_IRAO_" + w, T.drop("IRAO").mean()))
            if w == "full":
                mine.append((h, f, "D1_full", S.groupby("year")["L"].mean().mean()))
                for t in TK:
                    mine.append((h, f, f"bumaga_full_{t}", T[t]))
                for y in range(2017, 2026):
                    mine.append((h, f, f"god_{y}", S[S["year"] == y].groupby("ticker")["L"].mean().mean()))
            if w == "2019":
                for t in TK:
                    mine.append((h, f, f"bumaga_2019_{t}", T[t]))
M = pd.DataFrame(mine, columns=["h", "forma", "metrika", "moe"])
M.to_csv("V18_METRIKI.csv", index=False)
print(pd.DataFrame(chk).to_string())
G = lambda h, f, m: float(M[(M.h == h) & (M.forma == f) & (M.metrika == m)]["moe"].iloc[0])
dev_ = lambda h, f, w: (G(h, f, f"M17_{w}") / (TGT_FULL if w == "full" else TGT_2019)[h] - 1) * 100
Bf = lambda f: max(max(0.0, dev_(h, f, w)) for h in (1, 5, 22) for w in ("full", "2019"))

F = pd.DataFrame([dict(forma=f, B_pct=Bf(f), **{f"h{h}_{w}": dev_(h, f, w) for h in (1, 5, 22) for w in ("full", "2019")}) for f in FORMS])
F.to_csv("V18_FORMY.csv", index=False)
print(F.round(4).to_string())
print("формы с B = 0 (мои, B < 5e-7 после округления до 0,01 — 0,00):", [f for f in FORMS if round(Bf(f), 2) == 0.0], "; B > 0:", {f: round(Bf(f), 2) for f in FORMS if round(Bf(f), 2) > 0})

res = []
st = pd.read_csv(DOC / "krug_6/STUPENI.csv", sep=";", dtype=str)
for f in FORMS:
    a = st[(st["stupen"] == ST) & (st["forma"] == f)].iloc[0]
    for h in (1, 5, 22):
        for m_ in ("M17_dev", "M17_full", "M17_2019", "D1_full", "M16_bez_IRAO_full", "M16_bez_IRAO_2019"):
            v = G(h, f, m_)
            res.append(("STUPENI", f"{f}_h{h}_{m_}", v, num(a[f"h{h}_{m_}"]), abs(round(v, 4) - num(a[f"h{h}_{m_}"]))))
        for w in ("full", "2019"):
            v = dev_(h, f, w)
            res.append(("STUPENI", f"{f}_h{h}_otkl_{w}_pct", v, num(a[f"h{h}_otkl_{w}_pct"]), abs(round(v, 2) - num(a[f"h{h}_otkl_{w}_pct"]))))
            res.append(("STUPENI", f"{f}_h{h}_vklad_{w}_pct", max(0.0, v), num(a[f"h{h}_vklad_{w}_pct"]), abs(round(max(0.0, v), 2) - num(a[f"h{h}_vklad_{w}_pct"]))))
    res.append(("STUPENI", f"{f}_B_pct", Bf(f), num(a["B_pct"]), abs(round(Bf(f), 2) - num(a["B_pct"]))))
va = pd.read_csv(AD / "VSE_PARY.csv", sep=";", dtype=str)
for f in FORMS:
    r = va[(va["stupen"] == ST) & (va["forma"] == f)].iloc[0]
    for h in (1, 5, 22):
        for w in ("full", "2019"):
            v = dev_(h, f, w)
            res.append(("VSE_PARY", f"{f}_h{h}_otkl_{w}_pct", v, num(r[f"h{h}_otkl_{w}_pct"]), abs(round(v, 2) - num(r[f"h{h}_otkl_{w}_pct"]))))
    res.append(("VSE_PARY", f"{f}_B_pct", Bf(f), num(r["B_pct"]), abs(round(Bf(f), 2) - num(r["B_pct"]))))
FA = "T2c30"
tk = pd.read_csv(AD / "TIKERY.csv", sep=";", dtype=str)
tk = tk[(tk["kartina"] == "A") & (tk["stupen"] == ST) & (tk["forma"] == FA)]
c2019 = [c for c in tk.columns if c.startswith("qlike_2019")][0]
for _, r in tk.iterrows():
    h, t = int(r["h"]), r["tiker"]
    for w, col in (("full", "qlike_full"), ("2019", c2019)):
        v = G(h, FA, f"bumaga_{w}_{t}")
        res.append(("TIKERY", f"h{h}_{t}_{w}", v, num(r[col]), abs(round(v, 4) - num(r[col]))))
pg = pd.read_csv(AD / "PO_GODAM.csv", sep=";", dtype=str)
pg = pg[(pg["kartina"] == "A") & (pg["stupen"] == ST) & (pg["forma"] == FA)]
for _, r in pg.iterrows():
    v = G(int(r["h"]), FA, f"god_{int(r['god'])}")
    res.append(("PO_GODAM", f"h{r['h']}_{r['god']}", v, num(r["M17_goda"]), abs(round(v, 4) - num(r["M17_goda"]))))
vy = pd.read_csv(AD / "VYBOR.csv", sep=";", dtype=str)
vy = vy[(vy["kartina"] == "A") & (vy["stupen"] == ST) & (vy["forma"] == FA)]
for _, r in vy.iterrows():
    h = int(r["h"])
    for m_ in ("M17_dev", "M17_full", "M17_2019", "D1_full", "M16_bez_IRAO_full", "M16_bez_IRAO_2019"):
        v = G(h, FA, m_)
        res.append(("VYBOR_A", f"h{h}_{m_}", v, num(r[m_]), abs(round(v, 4) - num(r[m_]))))
    for w in ("full", "2019"):
        v = dev_(h, FA, w)
        res.append(("VYBOR_A", f"h{h}_otkl_{w}_pct", v, num(r[f"otkl_{w}_pct"]), abs(round(v, 2) - num(r[f"otkl_{w}_pct"]))))
R_ = pd.DataFrame(res, columns=["csv", "metrika", "moe", "avtor", "raz_posle_okrugl"])
R_.to_csv("V18_SVERKA.csv", index=False)
print(R_.groupby("csv").agg(n=("moe", "size"), bad=("raz_posle_okrugl", lambda s: int((s > 1e-9).sum())), max_raz=("raz_posle_okrugl", "max")).to_string())
print(R_[R_["raz_posle_okrugl"] > 1e-9].to_string())

EXP = {"T2c30": {(1, "full"): (0.3808, -2.36), (1, "2019"): (0.2698, -0.06), (5, "full"): (0.7205, -22.52), (5, "2019"): (0.3741, -2.83), (22, "full"): (0.9463, -13.98), (22, "2019"): (0.4555, -0.77)}}
for f, ex in EXP.items():
    ok = 0
    for (h, w), (m17, dv) in ex.items():
        v = G(h, f, f"M17_{w}")
        good = round(v, 4) == m17 and round(dev_(h, f, w), 2) == dv
        ok += good
        print(f"{f} h{h} {w}: моё M17 {v:.6f} -> {round(v, 4)} (автор {m17}); откл. {dev_(h, f, w):+.4f} % (автор {dv:+.2f}) {'совпало' if good else 'РАСХОЖДЕНИЕ'}")
    print(f, "числа из задания совпали:", ok, "из 6; B =", round(Bf(f), 4), "; односторонние вклады:", {f"h{h}_{w}": round(max(0.0, dev_(h, f, w)), 4) for h in (1, 5, 22) for w in ("full", "2019")})
print("T2p: отклонения:", {f"h{h}_{w}": round(dev_(h, "T2p", w), 2) for h in (1, 5, 22) for w in ("full", "2019")}, "; B =", round(Bf("T2p"), 4))
