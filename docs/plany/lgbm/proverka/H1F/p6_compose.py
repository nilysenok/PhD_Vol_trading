"""G6: состав ряда автора против F2f full (ключи, rv, строки), остановка торгов 2022 (vol20 / vol60 в первые 60 строк после возобновления), NaN и подстановки (Д4)."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/H1F")
import numpy as np
import pandas as pd

import pc

ok = True
au = pd.read_parquet(pc.AUTH / "H1-5.VOL.full.s0.parquet")
au["date"] = pd.to_datetime(au["date"])
assert au["date"].max() < pc.FWD
bs = pc.f2f_base()
print(f"автор: строк {len(au)}, дат {au['date'].nunique()}, бумаг {au['ticker'].nunique()}, {au['date'].min().date()} … {au['date'].max().date()}")
print(f"F2f 2017–2025: строк {len(bs)}, дат {bs['date'].nunique()}, бумаг {bs['ticker'].nunique()}")
a = au.sort_values(["date", "ticker"]).reset_index(drop=True)
b = bs.sort_values(["date", "ticker"]).reset_index(drop=True)
same_keys = len(a) == len(b) and (a["date"].to_numpy() == b["date"].to_numpy()).all() and (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all()
same_rv = bool(np.array_equal(a["rv"].to_numpy(), b["rv"].to_numpy()))
print("ключи (date, ticker) равны:", same_keys, "| rv побитно равен:", same_rv, "| дублей ключей автора:", int(a.duplicated(["date", "ticker"]).sum()))
nr = int((a["rv"] <= 0).sum())
print(f"строк с rv ≤ 0: {nr} → после исключения {len(a) - nr} (у обоих рядов одинаково: {int((b['rv'] <= 0).sum()) == nr})")
print("прогнозы автора: NaN", int(a["f"].isna().sum()), " inf", int((~np.isfinite(a["f"])).sum()), " ≤ 0", int((a["f"] <= 0).sum()), "; мин / макс f", float(a["f"].min()), float(a["f"].max()))
print("у бумаг строк:", a.groupby("ticker").size().agg(["min", "max"]).tolist(), " бумаг по 2017–2025 без пропусков дат относительно F2f: ", same_keys)
ok &= same_keys and same_rv and (len(a) - nr == 39488) and a["f"].notna().all() and (a["f"] > 0).all()
# сверка с моей: мой ряд = ряд автора по ключам (G3), здесь — доля ln F, отличающаяся от F2f
ens = pd.read_parquet(pc.SCR / "honest_ens_geo.parquet")
ens["date"] = pd.to_datetime(ens["date"])
m = ens.merge(b, on=["date", "ticker"], suffixes=("_c", "_b"))
dl = np.log(m["f_c"] / m["f_b"])
print(f"ln(F ансамбля / F F2f): среднее {dl.mean():+.4f}, ст.откл. {dl.std():.4f}, мин {dl.min():+.3f}, макс {dl.max():+.3f}")

# признаки в панели пар: NaN сохраняются (не подставляются)
inp, _ = pc.inputs()
pr = inp[0]
F = pd.read_parquet(pc.SCR / "mine_vol_full.parquet")
Z = pc.attach(pr, F)
print("в обучающей матрице: NaN vol20 =", int(np.isnan(Z[:, 0]).sum()), "vol60 =", int(np.isnan(Z[:, 1]).sum()), "из", len(Z),
      "(NaN остаётся NaN: X2 = hstack без заполнения; нулей-подстановок нет:", int(((Z == 0) & ~np.isnan(Z)).sum()) == int(((Z == 0)).sum()), ")")
nz = (pr["date"].dt.year.to_numpy()[np.isnan(Z[:, 0])])
print("NaN vol20 по годам даты:", pd.Series(nz).value_counts().sort_index().to_dict())

# остановка торгов 2022: строки панели после возобновления
P = pc.read_panel()
F = F.merge(P, on=["date", "ticker"], how="left")
print("\nОстановка торгов 28.02–23.03.2022: в панели нет строк; дни до: 2022-02-25, после: 2022-03-24")
rows = []
for t, g in F.sort_values(["ticker", "date"]).groupby("ticker"):
    g = g.reset_index(drop=True)
    k = int(g.index[g["date"] == pd.Timestamp("2022-03-24")][0]) if (g["date"] == pd.Timestamp("2022-03-24")).any() else None
    if k is None:
        continue
    post = g.iloc[k:k + 60]
    rows.append(post.assign(i=np.arange(len(post))))
R = pd.concat(rows)
print("бумаг, торгуемых 24.03.2022:", R["ticker"].nunique(), "(из 17)")
typ = F[(F["date"] >= "2019-01-01") & (F["date"] < "2022-01-01")]
print(f"типичный |vol20| в 2019–2021: медиана {typ['vol20'].abs().median():.3f}, 95 % {typ['vol20'].abs().quantile(.95):.3f}; |vol60| медиана {typ['vol60'].abs().median():.3f}")
for lo, hi in ((0, 1), (1, 10), (10, 20), (20, 60)):
    s = R[(R["i"] >= lo) & (R["i"] < hi)]
    print(f"  строки {lo}…{hi - 1} после возобновления: n={len(s)}, NaN vol20={int(s['vol20'].isna().sum())}, медиана |vol20|={s['vol20'].abs().median():.3f}, медиана |vol60|={s['vol60'].abs().median():.3f}, "
          f"макс |vol20|={s['vol20'].abs().max():.3f}, макс |vol60|={s['vol60'].abs().max():.3f}")
ex = R[R["ticker"] == "SBER"].head(12)[["date", "volume", "vol20", "vol60"]]
print("SBER, первые 12 строк после возобновления:\n" + ex.to_string(index=False))
# прогноз после остановки против F2f
w = m[(m["date"] >= "2022-03-24") & (m["date"] <= "2022-05-31")]
print(f"2022-03-24…05-31: ln(F/F2f) среднее {np.log(w['f_c'] / w['f_b']).mean():+.4f}, макс |.| {np.log(w['f_c'] / w['f_b']).abs().max():.3f}; NaN прогнозов {int(w['f_c'].isna().sum())}")
print("G6", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
