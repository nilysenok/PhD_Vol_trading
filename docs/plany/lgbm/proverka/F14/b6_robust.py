"""G10: H1-5.OBA — прочность. По годам к VOL и к F2f (М17 года, эффект, вклад в разность, Σ вкладов = разность), без каждого года (в т.ч. без 2020 и без 2022), DM (определение проекта, h = 1)
к VOL и к F2f на full и подпериодах, бутстрап по датам, по зёрнам (каждое зерно ансамбля против парного зерна), по бумагам, без выходных строк 2025; тест 2019: строки 2019 ряда и сверка
компонент отдельного прогона `t19/` (chain K1p и TR «а») с моими шагами 2017–2019.
Ряды OBA — автора (воспроизведены обучением, G9; сверка там же), VOL — автора (воспроизведён проверкой H1F), F2f — база."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import math
import pickle

import numpy as np
import pandas as pd
from scipy import stats as sps

import pc14 as pc
import h5lib as H  # dm_p / boot (нейтральные функции)

A = pc.AUTH.parent
rd = lambda p: pd.read_parquet(p, filters=[("date", "<", pc.FWD)])
ser = {"OBA": rd(A / "h1g/H1-5.OBA.full.s0.parquet"), "VOL": rd(A / "h1f/H1-5.VOL.full.s0.parquet"), "F2f": pc.f2f_base()}
Ls = {k: pc.losses(v)[["date", "ticker", "year", "rv", "q"]].rename(columns={"q": f"q_{k}"}) for k, v in ser.items()}
L = Ls["OBA"].merge(Ls["VOL"][["date", "ticker", "q_VOL"]], on=["date", "ticker"], validate="one_to_one").merge(Ls["F2f"][["date", "ticker", "q_F2f"]], on=["date", "ticker"], validate="one_to_one")
assert len(L) == 39488
n = L.groupby("ticker")["q_OBA"].transform("size").to_numpy(float)
for b in ("VOL", "F2f"):
    L[f"D_{b}"] = (L[f"q_{b}"] - L["q_OBA"]) / (17 * n)


def m17c(d, c):
    t = d.groupby("ticker")[c].mean()
    return float(t.mean()) if len(t) == 17 else float("nan")


def dm(D, h=1):
    D = np.asarray(D, float)
    T = len(D)
    lag = h - 1 + math.ceil(4 * (T / 100.0) ** (2 / 9))
    xc = D - D.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(xc[k:] @ xc[:-k]) / T
    t = D.mean() / math.sqrt(v / T) * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return t, float(sps.t.sf(t, T - 1))


def dm_sub(sub, b):
    nn = sub.groupby("ticker")["q_OBA"].transform("size").to_numpy(float)
    D = ((sub[f"q_{b}"] - sub["q_OBA"]) / (17 * nn)).groupby(sub["date"]).sum().sort_index().to_numpy()
    return dm(D)


mo = {c: m17c(L, f"q_{c}") for c in ("OBA", "VOL", "F2f")}
print("М17 full:", {k: round(v, 6) for k, v in mo.items()}, "строк", len(L))
res = {}
for b in ("VOL", "F2f"):
    diff = mo[b] - mo["OBA"]
    cy = L.groupby("year")[f"D_{b}"].sum()
    ident = abs(math.fsum(cy.to_numpy()) - diff)
    rows = []
    for y in range(2017, 2026):
        g, r = L[L["year"] == y], L[L["year"] != y]
        rows.append({"год": y, "строк": len(g), "М17_OBA": m17c(g, "q_OBA"), f"М17_{b}": m17c(g, f"q_{b}"), "эффект_года_%": 100 * (1 - m17c(g, "q_OBA") / m17c(g, f"q_{b}")),
                     "вклад_в_разность": cy[y], "доля_разности_%": 100 * cy[y] / diff, "эффект_без_года_%": 100 * (1 - m17c(r, "q_OBA") / m17c(r, f"q_{b}"))})
    Y = pd.DataFrame(rows)
    Y.to_csv(f"docs/plany/lgbm/proverka/F14/OBA_GODY_k_{b}.csv", index=False)
    print(f"\n=== OBA против {b}: разность М17 {diff:.6f} (эффект {100 * (1 - mo['OBA'] / mo[b]):+.3f} %), Σ вкладов лет {math.fsum(cy.to_numpy()):.12f}, |Δ| = {ident:.2e}")
    print(Y.round(5).to_string(index=False))
    res[f"ident_{b}"] = ident
    sub = []
    for nm, keep in (("full", L.index == L.index), ("без 2020", L["year"] != 2020), ("без 2022", L["year"] != 2022), ("без 2020 и 2022", ~L["year"].isin([2020, 2022])), ("2017–2021", L["year"] <= 2021),
                     ("2022–2025", L["year"] >= 2022), ("без строк выходных сессий (сб/вс)", ~(L["date"].dt.dayofweek >= 5))):
        s = L[keep]
        t, p = dm_sub(s, b)
        sub.append({"окно": nm, "строк": len(s), "М17_OBA": m17c(s, "q_OBA"), f"М17_{b}": m17c(s, f"q_{b}"), "эффект_%": 100 * (1 - m17c(s, "q_OBA") / m17c(s, f"q_{b}")), "DM_HLN": t, "p_односторонний": p})
    S = pd.DataFrame(sub)
    S.to_csv(f"docs/plany/lgbm/proverka/F14/OBA_OKNA_DM_k_{b}.csv", index=False)
    print(S.round(6).to_string(index=False))
    x = L.groupby("date")[f"D_{b}"].sum().sort_index().to_numpy()
    bs = []
    for blk in (1, 5):
        r = H.boot(x, B=4000, block=blk) * len(x)
        bs.append({"блок": blk, "среднее": float(r.mean()), "ст_откл": float(r.std()), "q2.5": float(np.quantile(r, .025)), "q97.5": float(np.quantile(r, .975)), f"P(OBA ≤ {b})": float((r >= 0).mean())})
    print(pd.DataFrame(bs).round(5).to_string(index=False))
    pd.DataFrame(bs).to_csv(f"docs/plany/lgbm/proverka/F14/OBA_BUTSTREP_k_{b}.csv", index=False)
    tr = []
    for t_ in sorted(set(L["ticker"])):
        r = {"бумага": t_}
        for nm, f in (("full", lambda d: d.index == d.index), ("2017–2021", lambda d: d["year"] <= 2021), ("2022–2025", lambda d: d["year"] >= 2022)):
            g = L[(L["ticker"] == t_) & f(L)]
            r[f"эффект_{nm}_%"] = 100 * (1 - g["q_OBA"].mean() / g[f"q_{b}"].mean())
        tr.append(r)
    T_ = pd.DataFrame(tr)
    T_.to_csv(f"docs/plany/lgbm/proverka/F14/OBA_BUMAGI_k_{b}.csv", index=False)
    print(f"бумаг лучше {b}: full {(T_['эффект_full_%'] > 0).sum()}, 2017–2021 {(T_['эффект_2017–2021_%'] > 0).sum()}, 2022–2025 {(T_['эффект_2022–2025_%'] > 0).sum()}; хуже на full: {T_.loc[T_['эффект_full_%'] <= 0, 'бумага'].tolist()}")

# --- по зёрнам: ансамбль зерна OBA против VOL того же зерна и против RG4f того же зерна
print("\nпо зёрнам (М17 full, ансамбль зерна):")
zr = []
for s in pc.SEEDS:
    o = pc.losses(rd(A / f"h1g/H1-5.OBA.full.s{s}.parquet"))
    v = pc.losses(rd(A / f"h1f/H1-5.VOL.full.s{s}.parquet"))
    pth = pc.EXT / f"data/regen/gl3v/T3/T3c5.RG4f.full.h1.s{s}.parquet"
    f = pc.losses(pd.read_parquet(pth, filters=[("date", "<", pc._bound(pth, pc.FWD))]))
    mo_, mv_, mf_ = pc.m17(o), pc.m17(v), pc.m17(f)
    zr.append({"зерно": s, "OBA": mo_, "VOL": mv_, "F2f(RG4f)": mf_, "эффект_к_VOL_%": 100 * (1 - mo_ / mv_), "эффект_к_F2f_%": 100 * (1 - mo_ / mf_), "OBA ≤ 0,370": mo_ <= 0.370})
Z = pd.DataFrame(zr)
Z.to_csv("docs/plany/lgbm/proverka/F14/OBA_ZERNA.csv", index=False)
print(Z.round(6).to_string(index=False))

# --- тест 2019: строки 2019 ряда; компоненты отдельного прогона t19/ против моих шагов (chain K1p и TR «а»)
y19 = L[L["year"] == 2019]
print(f"\nстроки 2019 общего ряда автора: М17 OBA {m17c(y19, 'q_OBA'):.9f} (T19.md: 0,264849454; Δ {m17c(y19, 'q_OBA') - 0.264849454:+.2e}), VOL {m17c(y19, 'q_VOL'):.6f} (T19.md 0,2703), F2f {m17c(y19, 'q_F2f'):.6f}")
res["m17_2019"] = m17c(y19, "q_OBA")
from models_v2.gl3v.t3 import post  # noqa: E402
d19 = []
for s in pc.SEEDS:
    t = pd.read_parquet(f"data/regen/gl3v_lgbm/t19/H1-5.OBA.t19.s{s}.parquet", filters=[("date", "<", pc.FWD)])
    if not all(pc.step_paths("oba", s, Y).exists() for Y in (2017, 2018, 2019)):
        print(f"зерно {s}: шаги 2017–2019 ещё не готовы"), d19.append(None)
        continue
    parts = {Y: pickle.load(open(pc.step_paths("oba", s, Y), "rb")) for Y in (2017, 2018, 2019)}
    c_t, c_e = (pd.concat([parts[Y]["chain"][k] for Y in parts]) for k in ("test", "es"))
    ck = post.apply_k("K1p", c_t, c_e)
    tr_raw = pd.concat([parts[Y]["tr"]["test"] for Y in parts])

    def cmpf(part, mine):
        a = t[(t["part"] == part) & (t["date"] >= "2019-01-01")].sort_values(["ticker", "date"]).reset_index(drop=True)
        b = mine[mine["date"] >= "2019-01-01"].sort_values(["ticker", "date"]).reset_index(drop=True)
        assert len(a) == len(b) == 4284 and (a["date"].to_numpy() == b["date"].to_numpy()).all()
        return float(np.abs(np.log(a["f"].to_numpy()) - np.log(b["f"].to_numpy())).max())
    d19.append((cmpf("chain", ck), cmpf("tr_a", tr_raw)))
    print(f"зерно {s}: t19/ chain K1p против моего шага 2019 max|Δ ln| {d19[-1][0]:.3e}; t19/ TR «а» (финальная на 2014–2018) против моего TR шага 2019 {d19[-1][1]:.3e}")
res["d19"] = d19
ok = res["ident_VOL"] <= 1e-12 and res["ident_F2f"] <= 1e-12 and abs(res["m17_2019"] - 0.264849454) <= 5e-5 and all(x is not None and max(x) <= 1e-9 for x in d19)
print("G10", "OK" if ok else "FAIL / ЧАСТИЧНО (см. выше)")
sys.exit(0 if ok else 1)
