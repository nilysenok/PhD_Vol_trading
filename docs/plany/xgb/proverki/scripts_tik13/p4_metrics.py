"""Пункт 4: метрики T12_13_a из сохранённых прогнозов своим кодом и сверка с csv автора -> VT13_METRIKI.csv, VT13_SVERKA.csv.
Окна: full = даты прогноза 2017–2025 (цель <= 31.12.2025); 2019 = даты прогноза 2019; dev = даты 2017–2021 и t⁺ <= 31.12.2021.
Формы: exp, T2a = +s2_tr/2, T2b = +s2_val/2, T2p = +s2_tr/4, T2c30/35/40 = +c*s2_tr. Строки rv <= 0 не входят. Запуск: python3 p4_metrics.py"""
import numpy as np, pandas as pd
from v13_lib import *

STAGE = "T12_13_a"
FORMS = {"exp": (0, None), "T2a": (0.5, "s2_tr"), "T2b": (0.5, "s2_val"), "T2p": (0.25, "s2_tr"), "T2c30": (0.30, "s2_tr"), "T2c35": (0.35, "s2_tr"),
         "T2c40": (0.40, "s2_tr")}
TGT_FULL = {1: 0.390, 5: 0.930, 22: 1.100}
TGT_2019 = {1: 0.270, 5: 0.385, 22: 0.459}
AD = DOC / "svodka"


def num(s):
    return float(str(s).replace(",", ".").replace("+", "")) if str(s) not in ("", "nan") else np.nan


def load(h):
    parts = []
    for Y in range(2017, 2026):
        for t in TK:
            q = pd.read_parquet(CELLS / STAGE / f"{t}_h{h}_{Y}.parquet")
            q["anchor"] = Y
            parts.append(q)
    d = pd.concat(parts, ignore_index=True)
    d["date"], d["tdate"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tdate"])
    return d


def losses(d):
    ok = d["rv"] > 0
    out = d[ok].copy()
    for f, (c, col) in FORMS.items():
        add = 0.0 if col is None else c * out[col].astype(float)
        fc = np.clip(np.exp(out["yhat"].astype(float) + add), EPS, None)
        r = out["rv"] / fc
        out["L_" + f] = r - np.log(r) - 1
    return out


mine, chk = [], []
for h in (1, 5, 22):
    d = load(h)
    chk.append(dict(h=h, rows=len(d), dup=int(d.duplicated(["ticker", "date"]).sum()), max_tdate=str(d["tdate"].max())[:10], max_date=str(d["date"].max())[:10],
                    year_ne_anchor=int((d["date"].dt.year != d["anchor"]).sum()), rv_le0=int((d["rv"] <= 0).sum()), n_tickers=d["ticker"].nunique(),
                    nan_yhat=int(d["yhat"].isna().sum())))
    L = losses(d)
    L["year"] = L["date"].dt.year
    wins = {"full": L, "2019": L[L["year"] == 2019], "dev": L[(L["year"] <= 2021) & (L["tdate"] <= pd.Timestamp("2021-12-31"))]}
    for f in FORMS:
        c = "L_" + f
        for w, S in wins.items():
            T = S.groupby("ticker")[c].mean()
            assert len(T) == 17
            mine.append((h, f, "M17_" + w, T.mean()))
            mine.append((h, f, "M16_bez_IRAO_" + w, T.drop("IRAO").mean()))
            if w == "full":
                yr = S.groupby("year")[c].mean()                  # D1: среднее годовых пул-QLIKE
                mine.append((h, f, "D1_full", yr.mean()))
                mine.append((h, f, "D1_dev_not_used", np.nan))
                for t in TK:
                    mine.append((h, f, f"bumaga_full_{t}", T[t]))
                for y in range(2017, 2026):
                    mine.append((h, f, f"god_{y}", S[S["year"] == y].groupby("ticker")[c].mean().mean()))
            if w == "2019":
                for t in TK:
                    mine.append((h, f, f"bumaga_2019_{t}", T[t]))
M = pd.DataFrame(mine, columns=["h", "forma", "metrika", "moe"]).dropna()
M.to_csv("VT13_METRIKI.csv", index=False)
print(pd.DataFrame(chk).to_string())
G = lambda h, f, m: float(M[(M.h == h) & (M.forma == f) & (M.metrika == m)]["moe"].iloc[0])

# 1) сверка со STUPENI krug_2 (все формы T12_13_a)
st = pd.read_csv(DOC / "krug_2/STUPENI.csv", sep=";", dtype=str)
st = st[st["stupen"] == STAGE].set_index("forma")
res, bad = [], []
for f in FORMS:
    for h in (1, 5, 22):
        for m_my, m_au in (("M17_dev", f"h{h}_M17_dev"), ("M17_full", f"h{h}_M17_full"), ("M17_2019", f"h{h}_M17_2019"), ("D1_full", f"h{h}_D1_full"),
                           ("M16_bez_IRAO_full", f"h{h}_M16_bez_IRAO_full"), ("M16_bez_IRAO_2019", f"h{h}_M16_bez_IRAO_2019")):
            if f not in st.index:
                continue
            a = num(st.loc[f, m_au])
            if np.isnan(a):
                continue
            v = G(h, f, m_my)
            res.append((f, h, m_my, v, a, abs(round(v, 4) - a)))
        # отклонения
        for w, tg in (("full", TGT_FULL), ("2019", TGT_2019)):
            if f in st.index:
                col = f"h{h}_otkl_{w}_pct"
                a = num(st.loc[f, col])
                v = (G(h, f, f"M17_{w}") / tg[h] - 1) * 100
                res.append((f, h, f"otkl_{w}_pct", v, a, abs(round(v, 2) - a)))
R = pd.DataFrame(res, columns=["forma", "h", "metrika", "moe", "avtor", "raz_posle_okrugl"])
print("STUPENI: сверено", len(R), "значений; расхождений после округления:", int((R["raz_posle_okrugl"] > 1e-9).sum()), "; max |raz|", R["raz_posle_okrugl"].max())
print(R[R["raz_posle_okrugl"] > 1e-9].to_string())

# 2) B (односторонняя мера) для каждой формы и сверка с VSE_PARY
va = pd.read_csv(AD / "VSE_PARY.csv", sep=";", dtype=str)
va = va[va["stupen"] == STAGE].set_index("forma")
brow = []
for f in FORMS:
    dev = {}
    for h in (1, 5, 22):
        dev[f"h{h}_full"] = G(h, f, "M17_full") / TGT_FULL[h] - 1
        dev[f"h{h}_2019"] = G(h, f, "M17_2019") / TGT_2019[h] - 1
    B = max(0.0, max(dev.values())) * 100
    au = num(va.loc[f, "B_pct"]) if f in va.index else np.nan
    brow.append(dict(forma=f, **{k: round(v * 100, 2) for k, v in dev.items()}, B_moe=round(B, 2), B_avtor=au))
print(pd.DataFrame(brow).to_string())
print("VSE_PARY, T12_13_a, формы:", list(va.index))
if "T2c35" in va.index:
    r = va.loc["T2c35"]
    print("VSE_PARY T2c35 откл.:", [r[c] for c in r.index if "otkl" in c], "B", r["B_pct"])
    mism = []
    for h in (1, 5, 22):
        for w, tg in (("full", TGT_FULL), ("2019", TGT_2019)):
            a = num(r[f"h{h}_otkl_{w}_pct"])
            v = (G(h, "T2c35", f"M17_{w}") / tg[h] - 1) * 100
            mism.append((h, w, round(v, 2), a, abs(round(v, 2) - a) < 1e-9))
    print(mism)
# VSE_PARY по всем формам этой ступени (все колонки отклонений)
bad = 0
for f in va.index:
    if f not in FORMS:
        continue
    for h in (1, 5, 22):
        for w, tg in (("full", TGT_FULL), ("2019", TGT_2019)):
            a = num(va.loc[f, f"h{h}_otkl_{w}_pct"])
            v = (G(h, f, f"M17_{w}") / tg[h] - 1) * 100
            if abs(round(v, 2) - a) > 1e-9:
                bad += 1
                print("VSE_PARY расхождение", f, h, w, round(v, 2), a)
print("VSE_PARY: форм сверено", len([f for f in va.index if f in FORMS]), "расхождений", bad)

# 3) TIKERY (A, T12_13_a, T2c35): full и 2019 по бумагам
tk = pd.read_csv(AD / "TIKERY.csv", sep=";", dtype=str)
tk = tk[(tk["kartina"] == "A") & (tk["stupen"] == STAGE) & (tk["forma"] == "T2c35")]
c2019 = [c for c in tk.columns if c.startswith("qlike_2019")][0]
mx, n = 0.0, 0
for _, r in tk.iterrows():
    h, t = int(r["h"]), r["tiker"]
    for a, k in ((num(r["qlike_full"]), f"bumaga_full_{t}"), (num(r[c2019]), f"bumaga_2019_{t}")):
        v = G(h, "T2c35", k)
        mx = max(mx, abs(round(v, 4) - a))
        n += 1
print("TIKERY: сверено", n, "значений, max |raz| после округления до 4 зн.:", mx)
# 4) PO_GODAM
pg = pd.read_csv(AD / "PO_GODAM.csv", sep=";", dtype=str)
pg = pg[(pg["kartina"] == "A") & (pg["stupen"] == STAGE) & (pg["forma"] == "T2c35")]
mx, n = 0.0, 0
for _, r in pg.iterrows():
    v = G(int(r["h"]), "T2c35", f"god_{int(r['god'])}")
    mx = max(mx, abs(round(v, 4) - num(r["M17_goda"])))
    n += 1
print("PO_GODAM: сверено", n, "значений, max |raz| после округления:", mx)
# 5) VYBOR (A)
vy = pd.read_csv(AD / "VYBOR.csv", sep=";", dtype=str)
vy = vy[(vy["kartina"] == "A")]
for _, r in vy.iterrows():
    h, f = int(r["h"]), r["forma"]
    row = {k: (G(h, f, k), num(r[c])) for k, c in (("M17_dev", "M17_dev"), ("M17_full", "M17_full"), ("M17_2019", "M17_2019"), ("D1_full", "D1_full"),
                                                    ("M16_bez_IRAO_full", "M16_bez_IRAO_full"), ("M16_bez_IRAO_2019", "M16_bez_IRAO_2019"))}
    print("VYBOR A h", h, {k: (round(a, 4), b) for k, (a, b) in row.items()})
