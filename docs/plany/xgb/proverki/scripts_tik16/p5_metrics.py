"""Пункт 5: метрики (T12_16s, T2p) и (T12_15, T2p) из сохранённых прогнозов своим кодом и сверка с csv автора -> V16_METRIKI.csv, V16_SVERKA.csv, V16_PARNOE.csv.
Окна: full = даты прогноза 2017–2025 (цель <= 31.12.2025); 2019 = даты прогноза 2019; dev = даты 2017–2021 и t⁺ <= 31.12.2021. Форма T2p = exp(ŷ + 0,25·s2_tr). Строки rv <= 0 не входят.
Запуск: python3 -W ignore p5_metrics.py"""
import numpy as np, pandas as pd
from lib16 import *

TGT_FULL = {1: 0.390, 5: 0.930, 22: 1.100}
TGT_2019 = {1: 0.270, 5: 0.385, 22: 0.459}
AD = DOC / "svodka"
AUTHOR_ST = {"T12_16s": DOC / "krug_4/STUPENI.csv", "T12_15": DOC / "krug_3/STUPENI.csv"}
C = 0.25


def num(s):
    return float(str(s).replace(",", ".").replace("+", "")) if str(s) not in ("", "nan") else np.nan


def load(stage, h):
    parts = []
    for Y in range(2017, 2026):
        for t in TK:
            q = pd.read_parquet(CELLS / stage / f"{t}_h{h}_{Y}.parquet")
            q["anchor"] = Y
            parts.append(q)
    d = pd.concat(parts, ignore_index=True)
    d["date"], d["tdate"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tdate"])
    return d


def losses(d):
    out = d[d["rv"] > 0].copy()
    fc = np.clip(np.exp(out["yhat"].astype(float) + C * out["s2_tr"].astype(float)), EPS, None)
    r = out["rv"] / fc
    out["L"] = r - np.log(r) - 1
    out["year"] = out["date"].dt.year
    return out


mine, chk, per = [], [], {}
for st in SRC:
    for h in (1, 5, 22):
        d = load(st, h)
        chk.append(dict(stage=st, h=h, rows=len(d), dup=int(d.duplicated(["ticker", "date"]).sum()), max_tdate=str(d["tdate"].max())[:10], max_date=str(d["date"].max())[:10],
                        year_ne_anchor=int((d["date"].dt.year != d["anchor"]).sum()), rv_le0=int((d["rv"] <= 0).sum()), n_tickers=d["ticker"].nunique(),
                        nan_yhat=int(d["yhat"].isna().sum()), nan_s2=int(d["s2_tr"].isna().sum()), after_2025=int((d["tdate"] > pd.Timestamp("2025-12-31")).sum())))
        L = losses(d)
        wins = {"full": L, "2019": L[L["year"] == 2019], "dev": L[(L["year"] <= 2021) & (L["tdate"] <= pd.Timestamp("2021-12-31"))]}
        for w, S in wins.items():
            T = S.groupby("ticker")["L"].mean()
            assert len(T) == 17
            per[(st, h, w)] = T
            mine.append((st, h, "M17_" + w, T.mean()))
            mine.append((st, h, "M16_bez_IRAO_" + w, T.drop("IRAO").mean()))
            if w == "full":
                mine.append((st, h, "D1_full", S.groupby("year")["L"].mean().mean()))
                for t in TK:
                    mine.append((st, h, f"bumaga_full_{t}", T[t]))
                for y in range(2017, 2026):
                    mine.append((st, h, f"god_{y}", S[S["year"] == y].groupby("ticker")["L"].mean().mean()))
            if w == "2019":
                for t in TK:
                    mine.append((st, h, f"bumaga_2019_{t}", T[t]))
M = pd.DataFrame(mine, columns=["stage", "h", "metrika", "moe"])
M.to_csv("V16_METRIKI.csv", index=False)
print(pd.DataFrame(chk).to_string())
G = lambda st, h, m: float(M[(M.stage == st) & (M.h == h) & (M.metrika == m)]["moe"].iloc[0])

res = []
for st in SRC:
    a = pd.read_csv(AUTHOR_ST[st], sep=";", dtype=str)
    a = a[(a["stupen"] == st) & (a["forma"] == "T2p")].iloc[0]
    for h in (1, 5, 22):
        for m_my in ("M17_dev", "M17_full", "M17_2019", "D1_full", "M16_bez_IRAO_full", "M16_bez_IRAO_2019"):
            v = G(st, h, m_my)
            res.append((st, "STUPENI", f"h{h}_{m_my}", v, num(a[f"h{h}_{m_my}"]), abs(round(v, 4) - num(a[f"h{h}_{m_my}"]))))
        for w, tg in (("full", TGT_FULL), ("2019", TGT_2019)):
            v = (G(st, h, f"M17_{w}") / tg[h] - 1) * 100
            res.append((st, "STUPENI", f"h{h}_otkl_{w}_pct", v, num(a[f"h{h}_otkl_{w}_pct"]), abs(round(v, 2) - num(a[f"h{h}_otkl_{w}_pct"]))))
            res.append((st, "STUPENI", f"h{h}_vklad_{w}_pct", max(0.0, v), num(a[f"h{h}_vklad_{w}_pct"]), abs(round(max(0.0, v), 2) - num(a[f"h{h}_vklad_{w}_pct"]))))
    B = max(max(0.0, (G(st, h, f"M17_{w}") / tg[h] - 1) * 100) for h in (1, 5, 22) for w, tg in (("full", TGT_FULL), ("2019", TGT_2019)))
    res.append((st, "STUPENI", "B_pct", B, num(a["B_pct"]), abs(round(B, 2) - num(a["B_pct"]))))
    va = pd.read_csv(AD / "VSE_PARY.csv", sep=";", dtype=str)
    va = va[(va["stupen"] == st) & (va["forma"] == "T2p")].iloc[0]
    for h in (1, 5, 22):
        for w, tg in (("full", TGT_FULL), ("2019", TGT_2019)):
            v = (G(st, h, f"M17_{w}") / tg[h] - 1) * 100
            res.append((st, "VSE_PARY", f"h{h}_otkl_{w}_pct", v, num(va[f"h{h}_otkl_{w}_pct"]), abs(round(v, 2) - num(va[f"h{h}_otkl_{w}_pct"]))))
    res.append((st, "VSE_PARY", "B_pct", B, num(va["B_pct"]), abs(round(B, 2) - num(va["B_pct"]))))
    print(st, "B (односторонняя) моя:", round(B, 2), "; отклонения:", {f"h{h}_{w}": round((G(st, h, f"M17_{w}") / tg[h] - 1) * 100, 2) for h in (1, 5, 22) for w, tg in (("full", TGT_FULL), ("2019", TGT_2019))})

# svodka/TIKERY, PO_GODAM, VYBOR для T12_16s·T2p (kartina A)
st = "T12_16s"
tk = pd.read_csv(AD / "TIKERY.csv", sep=";", dtype=str)
tk = tk[(tk["kartina"] == "A") & (tk["stupen"] == st) & (tk["forma"] == "T2p")]
c2019 = [c for c in tk.columns if c.startswith("qlike_2019")][0]
for _, r in tk.iterrows():
    h, t = int(r["h"]), r["tiker"]
    for w, col in (("full", "qlike_full"), ("2019", c2019)):
        v = G(st, h, f"bumaga_{w}_{t}")
        res.append((st, "TIKERY", f"h{h}_{t}_{w}", v, num(r[col]), abs(round(v, 4) - num(r[col]))))
pg = pd.read_csv(AD / "PO_GODAM.csv", sep=";", dtype=str)
pg = pg[(pg["kartina"] == "A") & (pg["stupen"] == st) & (pg["forma"] == "T2p")]
for _, r in pg.iterrows():
    v = G(st, int(r["h"]), f"god_{int(r['god'])}")
    res.append((st, "PO_GODAM", f"h{r['h']}_{r['god']}", v, num(r["M17_goda"]), abs(round(v, 4) - num(r["M17_goda"]))))
vy = pd.read_csv(AD / "VYBOR.csv", sep=";", dtype=str)
vy = vy[(vy["kartina"] == "A")]
for _, r in vy.iterrows():
    h = int(r["h"])
    for m in ("M17_dev", "M17_full", "M17_2019", "D1_full", "M16_bez_IRAO_full", "M16_bez_IRAO_2019"):
        v = G(st, h, m)
        res.append((st, "VYBOR_A", f"h{h}_{m}", v, num(r[m]), abs(round(v, 4) - num(r[m]))))
R_ = pd.DataFrame(res, columns=["stage", "csv", "metrika", "moe", "avtor", "raz_posle_okrugl"])
R_.to_csv("V16_SVERKA.csv", index=False)
print(R_.groupby(["stage", "csv"]).agg(n=("moe", "size"), bad=("raz_posle_okrugl", lambda s: int((s > 1e-9).sum())), max_raz=("raz_posle_okrugl", "max")).to_string())
print(R_[R_["raz_posle_okrugl"] > 1e-9].to_string())

# парное сравнение T12_16s и T12_15 (T2p) по бумагам и шум одной цифры
pr = []
for h in (1, 5, 22):
    for w in ("full", "2019"):
        a, b = per[("T12_16s", h, w)], per[("T12_15", h, w)]
        dd = a - b
        se = float(a.std(ddof=1) / np.sqrt(17))
        pr.append(dict(h=h, window=w, M17_16s=a.mean(), M17_15=b.mean(), diff=dd.mean(), se_diff=float(dd.std(ddof=1) / np.sqrt(17)), t=float(dd.mean() / (dd.std(ddof=1) / np.sqrt(17))),
                       n_better_16s=int((dd < 0).sum()), se_M17_16s=se, M17_16s_minus_LSRG=float(a.drop("LSRG").mean()), target=(TGT_FULL if w == "full" else TGT_2019)[h]))
P = pd.DataFrame(pr)
P.to_csv("V16_PARNOE.csv", index=False)
print(P.to_string())
