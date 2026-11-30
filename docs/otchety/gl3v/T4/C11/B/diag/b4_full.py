"""C11-B, full 2017–2025 — только агрегаты «просмотр» (71), не выбор (70) (arhitektor, Р7-ARH-B).

1) Вклад дат цели t⁺ в М17 full P5½ (5 крупнейших) и доля 2022.
2) Чувствительность: М17 full P5½, если прогноз на 4 датах d с t⁺ ∈ 22.02–24.03.2022 выше в k раз (не модель — мера хрупкости метрики).
3) F5c к P5½ на full: шоковые 1 % дат (по потере P5½) и остальные даты; то же на dev (сравнение линз).
4) Сессии выходного дня по годам (d — суббота/воскресенье) и смещение ln c* у HH½ и P5½ по типу дня d + 1 (рабочий / выходной).
Запуск из корня копии: python3 -W ignore docs/otchety/gl3v/T4/C11/B/diag/b4_full.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b_common as B  # noqa: E402

fl, dv = B.full(), B.dev()
y = fl["y"].to_numpy()
q = B.qlike(y, fl["p5"].to_numpy())
g = pd.DataFrame({"tk": fl["ticker"], "tp": fl["tp"], "d": fl["date"], "q": q})
n_i = g.groupby("tk")["q"].size()
c = g.groupby(["tk", "tp"])["q"].sum().unstack(fill_value=0.0).div(n_i, axis=0).mean(axis=0).sort_values(ascending=False)
tot = B.m17v(fl, fl["p5"])
print(f"М17 full P5½ {tot:.5f}; 5 крупнейших дат t⁺ (вклад, доля):", ", ".join(f"{k.date()} {v:.4f} ({v / tot:.2f})" for k, v in c.head(5).items()))
dd = g.groupby("d")["q"].sum()
print("d ↔ t⁺ крупнейших:", g[g["tp"].isin(c.head(3).index)].groupby("tp")["d"].agg(["min", "max", "size"]).to_string())

sh = (fl["tp"] >= "2022-02-22") & (fl["tp"] <= "2022-03-24")
print(f"\nпар с t⁺ ∈ [22.02.2022; 24.03.2022]: {int(sh.sum())}, дат d: {fl.loc[sh, 'date'].nunique()} ({', '.join(str(x.date()) for x in sorted(fl.loc[sh, 'date'].unique()))})")
for k in (1.05, 1.10, 1.20, 1.50):
    lf = fl["p5"].to_numpy() + np.where(sh, np.log(k), 0.0)
    print(f"  прогноз ×{k} только на этих парах: М17 full {B.m17v(fl, lf):.5f} ({100 * (1 - B.m17v(fl, lf) / tot):+.2f} %)")
for nm, cc in (("F⁰", "lf0"), ("L", "ll"), ("P5½", "p5"), ("F5c", "f5c"), ("ANC", "anc")):
    lnr = np.log(y[sh] / np.exp(fl.loc[sh, cc].to_numpy()))
    print(f"  {nm}: на этих парах mean ln(y/F) {lnr.mean():+.3f}, max {lnr.max():+.3f}; М17 full без них {B.m17v(fl, fl[cc], ~sh.to_numpy()):.5f}")


def lens(d, title):
    qb = B.qlike(d["y"].to_numpy(), d["p5"].to_numpy())
    s = pd.Series(qb).groupby(d["date"].to_numpy()).sum().sort_values(ascending=False)
    top = s.index.values[: max(1, len(s) // 100)]
    mt = np.isin(d["date"].to_numpy(), top)
    for nm, cc in (("F5c", "f5c"), ("ANC", "anc"), ("F⁰", "lf0"), ("L", "ll")):
        a = 100 * (1 - B.m17v(d, d[cc], mt) / B.m17v(d, d["p5"], mt))
        b = 100 * (1 - B.m17v(d, d[cc], ~mt) / B.m17v(d, d["p5"], ~mt))
        print(f"{title} {nm} к P5½: шоковые 1 % дат ({len(top)} дат) {a:+.2f} %; остальные {b:+.2f} %")


print()
lens(dv, "dev")
lens(fl, "full")

print("\n## сессии выходного дня (d — сб/вс) по годам, строк h5 full")
wk = fl["date"].dt.dayofweek >= 5
print(fl.assign(wk=wk).groupby("year")["wk"].sum().to_dict())
# тип дня d + 1 (цель HH½): следующая сессия бумаги — выходной день
nxt = fl.sort_values(["ticker", "date"]).groupby("ticker")["date"].shift(-1)
fl = fl.assign(n1=nxt.reindex(fl.index))
for Y in (2019, 2023, 2024, 2025):
    m = (fl["year"] == Y).to_numpy()
    for typ, mk in (("d+1 рабочий", fl["n1"].dt.dayofweek < 5), ("d+1 выходной", fl["n1"].dt.dayofweek >= 5)):
        mm = m & mk.to_numpy()
        if mm.sum() < 20:
            continue
        hh = np.log((y[mm] / np.exp(fl.loc[mm, "hh"].to_numpy())).mean())
        p = np.log((y[mm] / np.exp(fl.loc[mm, "p5"].to_numpy())).mean())
        print(f"{Y} {typ}: строк {int(mm.sum())}, ln c* HH½ {hh:+.3f}, P5½ {p:+.3f}")
