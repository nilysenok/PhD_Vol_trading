"""C11-B, разбор переноса dev → full на h5 (arhitektor, Р7-ARH-B). Dev — диагностика; full — только агрегаты «просмотр» (71).

Печатает: сверку с C8/C9; М17 по годам рядов; смещение уровня ln(y/F) и долю потерь недопрогноза; вклад лет в М17 full;
концентрацию потерь (доля 10 худших дат года); оракульные веса по годам (P5½: F⁰ ↔ L; F5c: P5½ ↔ HH½); бумаги.
Запуск из корня копии: python3 -W ignore docs/otchety/gl3v/T4/C11/B/diag/b1_razbor.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b_common as B  # noqa: E402

dv, fl = B.dev(), B.full()
print("СВЕРКА dev P5½", round(B.m17v(dv, dv["p5"]), 5), "F5c", round(B.m17v(dv, dv["f5c"]), 5),
      "| строк", len(dv), "даты", dv["date"].min().date(), "…", dv["date"].max().date())
print("СВЕРКА full P5½", round(B.m17v(fl, fl["p5"]), 5), "F5c", round(B.m17v(fl, fl["f5c"]), 5), "ANC", round(B.m17v(fl, fl["anc"]), 5),
      "| строк", len(fl), "даты", fl["date"].min().date(), "…", fl["date"].max().date())
ok_dev = (fl["date"] <= B.DEV_END) & (fl["tp"] <= B.DEV_END)
m = fl[ok_dev].merge(dv[["date", "ticker", "p5", "f5c"]], on=["date", "ticker"], suffixes=("", "_d"))
print("сверка full∩dev = dev: строк", len(m), "max|Δ P5½|", float(np.abs(m["p5"] - m["p5_d"]).max()), "max|Δ F5c|", float(np.abs(m["f5c"] - m["f5c_d"]).max()))

SER = [("F⁰ HAR-C", "lf0"), ("L LightGBM", "ll"), ("X XGBoost", "lx"), ("P5½", "p5"), ("ANC C7", "anc"), ("F5c", "f5c"), ("HH½(d)", "hh")]


def table(d, title):
    print(f"\n## {title}: М17 по годам")
    print("ряд | всего | " + " | ".join(str(y) for y in sorted(d["year"].unique())))
    for nm, c in SER:
        if d[c].isna().any():
            continue
        by = B.by_year(d, d[c])
        print(f"{nm} | {B.m17v(d, d[c]):.4f} | " + " | ".join(f"{v:.4f}" for v in by.values()))


def bias(d, title):
    print(f"\n## {title}: ln c* = ln mean(y/F) (QLIKE-оптимальный множитель уровня, + — недопрогноз), по годам; доля потерь при y > F")
    yr = d["year"].to_numpy()
    for nm, c in SER:
        if d[c].isna().any():
            continue
        r = d["y"].to_numpy() / np.exp(d[c].to_numpy())
        q = B.qlike(d["y"].to_numpy(), d[c].to_numpy())
        out = []
        for y in sorted(set(yr)):
            mm = yr == y
            out.append(f"{np.log(r[mm].mean()):+.3f}/{q[mm & (r > 1)].sum() / q[mm].sum():.2f}")
        print(nm, "|", " | ".join(out))


def contrib(d, c, title):
    """Вклад года в М17 = mean_i (n_iY / n_i) · mean_{t∈Y} q_it — сумма по годам = М17."""
    q = pd.Series(B.qlike(d["y"].to_numpy(), d[c].to_numpy()))
    g = pd.DataFrame({"tk": d["ticker"], "yr": d["year"], "q": q})
    n_i = g.groupby("tk")["q"].size()
    s = g.groupby(["tk", "yr"])["q"].sum().unstack(fill_value=0.0).div(n_i, axis=0).mean(axis=0)
    print(f"{title} {c}: вклад лет в М17 (сумма {s.sum():.4f}):", {int(k): round(v, 4) for k, v in s.items()})
    return s


def concentration(d, c, years, title):
    q = B.qlike(d["y"].to_numpy(), d[c].to_numpy())
    g = pd.DataFrame({"date": d["date"], "yr": d["year"], "q": q})
    for y in years:
        gg = g[g["yr"] == y]
        s = gg.groupby("date")["q"].sum().sort_values(ascending=False)
        top = s.head(10)
        print(f"{title} {c} {y}: доля 10 худших дат в сумме потерь года {top.sum() / s.sum():.2f}; доля 1 % худших строк "
              f"{np.sort(gg['q'].to_numpy())[::-1][:max(1, len(gg) // 100)].sum() / gg['q'].sum():.2f}; даты: "
              + ", ".join(f"{k.date()}({v / s.sum():.2f})" for k, v in top.head(5).items()))


def oracle_w(d, la, lb, title, grid=np.linspace(-0.5, 1.5, 81)):
    yr = d["year"].to_numpy()
    y = d["y"].to_numpy()
    res = {}
    for Y in sorted(set(yr)) + ["all"]:
        mm = np.ones(len(y), bool) if Y == "all" else yr == Y
        dd = d[mm]
        vals = [B.m17(dd, B.qlike(y[mm], (1 - g) * d[la].to_numpy()[mm] + g * d[lb].to_numpy()[mm])) for g in grid]
        res[Y] = round(float(grid[int(np.argmin(vals))]), 3)
    print(f"{title}: оракульный вес ln F = (1−w)·{la} + w·{lb} по годам:", res)


table(dv, "dev 2017–2021")
table(fl, "full 2017–2025 (просмотр)")
bias(dv, "dev")
bias(fl, "full (просмотр)")
print()
for c in ("lf0", "ll", "p5", "f5c", "hh"):
    contrib(fl, c, "full")
print()
for c in ("p5", "f5c"):
    concentration(dv, c, [2018, 2020], "dev")
    concentration(fl, c, [2022, 2025], "full")
print()
oracle_w(dv, "lf0", "ll", "dev P5½-семья (F⁰ → L)")
oracle_w(fl, "lf0", "ll", "full P5½-семья (F⁰ → L)")
oracle_w(dv, "p5", "hh", "dev F5c-семья (P5½ → HH½)")
oracle_w(fl, "p5", "hh", "full F5c-семья (P5½ → HH½)")
oracle_w(dv, "lf0", "lx", "dev (F⁰ → X)")
oracle_w(fl, "lf0", "lx", "full (F⁰ → X)")

print("\n## full без 2022 и 2023–2025 (просмотр)")
for nm, c in SER:
    a = B.m17v(fl, fl[c], (fl["year"] != 2022).to_numpy())
    b = B.m17v(fl, fl[c], (fl["year"] >= 2023).to_numpy())
    print(f"{nm}: без 2022 {a:.4f}; 2023–2025 {b:.4f}")

print("\n## бумаги: F5c лучше P5½ (число из 17) и P5½ лучше F⁰")
for d, nm, mk in ((dv, "dev 2018–2021", dv["year"] >= 2018), (fl, "full 2022–2025", fl["year"] >= 2022)):
    dd = d[mk.to_numpy()]
    y = dd["y"].to_numpy()
    t = dd["ticker"].to_numpy()
    def wins(a, b):
        qa, qb = B.qlike(y, dd[a].to_numpy()), B.qlike(y, dd[b].to_numpy())
        return sum(qa[t == k].mean() < qb[t == k].mean() for k in np.unique(t))
    print(nm, "F5c<P5½:", wins("f5c", "p5"), "| P5½<F⁰:", wins("p5", "lf0"), "| L<F⁰:", wins("ll", "lf0"), "| ANC<P5½:", wins("anc", "p5"))

# Δ % к P5½ по годам (dev + full), прирост F5c и F⁰ — какая часть переноса ломается в каком году
print("\n## Δ % к P5½ по годам (+ — лучше P5½)")
for d, nm in ((dv, "dev"), (fl, "full")):
    for c in ("f5c", "lf0", "ll", "anc"):
        a, b = B.by_year(d, d[c]), B.by_year(d, d["p5"])
        print(nm, c, {k: round(100 * (1 - a[k] / b[k]), 2) for k in a})
