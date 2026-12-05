"""G8: пустые значения lx / lx5 в строках full 2017–2025: причина по годам (по своим таблицам дней из баров), вклад этих строк в М17 против VOL (тождество Σ частей = разность),
известность на день d, поведение модели на строках 2025 с выходными сессиями. Ряды — автора (OBA, VOL; ключи те же, G9 подтверждает OBA побитно), F2f — база."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import math

import numpy as np
import pandas as pd

import bars14 as B
import pc14 as pc

AUTH = pc.AUTH.parent
M = pd.read_parquet(pc.SCR / "mine_oba_full.parquet")
panel = pc.read_panel()
M = M.merge(panel[["date", "ticker", "volume"]], on=["date", "ticker"], how="left", validate="one_to_one")
M["year"] = M["date"].dt.year
M = M[(M["year"] >= 2017) & (M["year"] <= 2025)]
days = {t: pd.read_parquet(pc.SCR / f"days_{t}.parquet").set_index("date") for t in B.TICKERS}


def reason(r):
    if not (np.isnan(r["lx"]) or np.isnan(r["lx5"])):
        return ""
    d = days[r["ticker"]]
    if r["date"] not in d.index:
        return "нет баров основной сессии у этой даты панели"
    x = d.loc[r["date"]]
    if x["dow"] >= 5:
        return "выходной день (суббота / воскресенье)"
    if x["K"] < B.MIN_BARS:
        return "короткий день (< 42 баров основной сессии)"
    if not (x["xD"] > 0):
        return "RV основной сессии = 0 (x_D не определён)"
    return "lx5: в окне пяти сессий есть пустая (lx есть)"


nanrows = M[M["lx"].isna() | M["lx5"].isna()].copy()
nanrows["причина"] = [reason(r) for _, r in nanrows.iterrows()]
T = nanrows.groupby(["year", "причина"]).size().unstack(fill_value=0)
T["всего"] = T.sum(axis=1)
au = pd.read_csv("docs/plany/lgbm/vorota/H1-5.OBA/NAN_PO_GODAM.csv").set_index("year")
T["у_автора_nan_lx"] = au["nan_lx"]
T["у_автора_nan_lx5"] = au["nan_lx5"]
T = T.reindex(range(2017, 2026), fill_value=0)
T.loc["все"] = T.sum()
T.to_csv("docs/plany/lgbm/proverka/F14/OBA_NAN_PRICHINY.csv")
print(T.to_string())
okc = bool((T.loc[list(range(2017, 2026)), "всего"].to_numpy() == au["nan_lx"].to_numpy()).all() and (T.loc[list(range(2017, 2026)), "всего"].to_numpy() == au["nan_lx5"].to_numpy()).all())
print("числа по годам = NAN_PO_GODAM.csv автора:", okc, "; всего пустых строк", len(nanrows))
print("пустые lx и lx5 в одних и тех же строках:", bool((M["lx"].isna() == M["lx5"].isna()).all()))

# выходные сессии 2025: что в панели и в барах
wk = nanrows[nanrows["причина"].str.startswith("выходной")]
wd = pd.Series({t: int(((days[t]["dow"] >= 5) & (days[t].index.year == 2025)).sum()) for t in B.TICKERS})
kk = pd.concat([days[t][(days[t]["dow"] >= 5) & (days[t].index.year == 2025)]["K"] for t in B.TICKERS])
print(f"выходных сессий 2025 с барами основной сессии (по всем бумагам): {len(kk)}; число баров медиана {kk.median():.0f}, min {kk.min()}, max {kk.max()}; первая дата выходной сессии {min(days[t][days[t]['dow'] >= 5].index.min() for t in B.TICKERS if (days[t]['dow'] >= 5).any()).date()}")
print("выходных сессий до 2025-03-01 в барах (все бумаги):", int(sum(((days[t]["dow"] >= 5) & (days[t].index < '2025-03-01')).sum() for t in B.TICKERS)))
wr = M[(M["date"].dt.dayofweek >= 5)]
print(f"строк панели на выходные: всего {len(wr)}; по годам {wr.groupby('year').size().to_dict()}")

# --- вклад в М17 против VOL (ряды автора)
oba = pc.losses(pd.read_parquet(AUTH / "h1g/H1-5.OBA.full.s0.parquet", filters=[("date", "<", pc.FWD)])).rename(columns={"q": "q_oba"})
vol = pc.losses(pd.read_parquet(AUTH / "h1f/H1-5.VOL.full.s0.parquet", filters=[("date", "<", pc.FWD)])).rename(columns={"q": "q_vol"})
f2f = pc.losses(pc.f2f_base()).rename(columns={"q": "q_f2f"})
L = oba[["date", "ticker", "year", "rv", "q_oba"]].merge(vol[["date", "ticker", "q_vol"]], on=["date", "ticker"], validate="one_to_one").merge(f2f[["date", "ticker", "q_f2f"]], on=["date", "ticker"], validate="one_to_one")
L = L.merge(nanrows[["date", "ticker", "причина"]], on=["date", "ticker"], how="left")
L["причина"] = L["причина"].fillna("lx, lx5 определены")
assert len(L) == 39488
n = L.groupby("ticker")["q_oba"].transform("size").to_numpy(float)
L["D_vol"] = (L["q_vol"] - L["q_oba"]) / (17 * n)
L["D_f2f"] = (L["q_f2f"] - L["q_oba"]) / (17 * n)
m_oba, m_vol, m_f2f = (L.groupby("ticker")[c].mean().mean() for c in ("q_oba", "q_vol", "q_f2f"))
print(f"М17 full: OBA {m_oba:.6f}, VOL {m_vol:.6f}, F2f {m_f2f:.6f}; разность (VOL − OBA) {m_vol - m_oba:.6f}, (F2f − OBA) {m_f2f - m_oba:.6f}")
rows = []
for nm, g in L.groupby("причина"):
    rows.append({"группа строк": nm, "строк в М17": len(g), "доля строк_%": 100 * len(g) / len(L), "средняя_потеря_OBA": g["q_oba"].mean(), "средняя_потеря_VOL": g["q_vol"].mean(), "средняя_потеря_F2f": g["q_f2f"].mean(),
                 "вклад_в_разность_VOL−OBA": g["D_vol"].sum(), "доля_разности_%": 100 * g["D_vol"].sum() / (m_vol - m_oba), "вклад_в_разность_F2f−OBA": g["D_f2f"].sum()})
C = pd.DataFrame(rows)
C.to_csv("docs/plany/lgbm/proverka/F14/OBA_NAN_VKLAD_M17.csv", index=False)
print(C.round(6).to_string(index=False))
ident = abs(C["вклад_в_разность_VOL−OBA"].sum() - (m_vol - m_oba))
print(f"Σ вкладов групп = разность: |Δ| = {ident:.2e}")
# по годам: пустые строки против остальных
rows = []
for y in range(2017, 2026):
    g = L[L["year"] == y]
    e = g[g["причина"] != "lx, lx5 определены"]
    r = g[g["причина"] == "lx, lx5 определены"]
    rows.append({"год": y, "пустых строк в М17": len(e), "потеря_OBA_пустые": e["q_oba"].mean() if len(e) else np.nan, "потеря_VOL_пустые": e["q_vol"].mean() if len(e) else np.nan,
                 "потеря_OBA_прочие": r["q_oba"].mean(), "потеря_VOL_прочие": r["q_vol"].mean(), "вклад_пустых_в_разность_VOL−OBA": e["D_vol"].sum(), "вклад_прочих": r["D_vol"].sum()})
Y = pd.DataFrame(rows)
Y.to_csv("docs/plany/lgbm/proverka/F14/OBA_NAN_GODY.csv", index=False)
print(Y.round(6).to_string(index=False))
# М17 без пустых строк у обоих рядов (описательно)
r = L[L["причина"] == "lx, lx5 определены"]
tt = r.groupby("ticker")[["q_oba", "q_vol", "q_f2f"]].mean()
if len(tt) == 17:
    a, v, f = tt.mean()
    print(f"М17 только по строкам с определёнными lx, lx5 ({len(r)}): OBA {a:.6f}, VOL {v:.6f}, F2f {f:.6f}; эффект к VOL {100 * (1 - a / v):+.3f} %, к F2f {100 * (1 - a / f):+.3f} %")
# выходные строки 2025: уровень RV в панели против будней; выходные строки — кто как предсказал
we =L[L["причина"].str.startswith("выходной")]
wk_rv = L[(L["date"].dt.dayofweek >= 5) & (L["year"] == 2025)]["rv"]
wd_rv = L[(L["year"] == 2025) & (L["date"].dt.dayofweek < 5)]["rv"]
print(f"RV цели 2025 (строки М17): выходные строки медиана {wk_rv.median():.3e} (строк {len(wk_rv)}), будни {wd_rv.median():.3e} (строк {len(wd_rv)})")
sh = L[L["year"] == 2025]
print(f"2025 М17-строки: всего {len(sh)}; выходных {len(wk_rv)}; потеря OBA − VOL (отрицательно = OBA лучше): выходные {(we['q_oba'] - we['q_vol']).mean():+.4f}, будни 2025 "
      f"{(sh[sh['причина'] == 'lx, lx5 определены']['q_oba'] - sh[sh['причина'] == 'lx, lx5 определены']['q_vol']).mean():+.4f}")
# вклад выходных строк 2025 в разность (VOL − OBA) и разность 2025 целиком
dv = sh["D_vol"].sum()
print(f"вклад всего 2025 в разность VOL − OBA {dv:+.6f} ({100 * dv / (m_vol - m_oba):.1f} % разности), в том числе выходные {we[we['year'] == 2025]['D_vol'].sum():+.6f}, будни {dv - we[we['year'] == 2025]['D_vol'].sum():+.6f}")
print(f"2025 выходные строки в М17 ({len(we)}): средняя потеря OBA {we['q_oba'].mean():.4f}, VOL {we['q_vol'].mean():.4f}, F2f {we['q_f2f'].mean():.4f}")
print("G8", "OK" if okc and ident <= 1e-12 else "FAIL")
sys.exit(0 if okc and ident <= 1e-12 else 1)
