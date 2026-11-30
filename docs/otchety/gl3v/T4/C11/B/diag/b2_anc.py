"""C11-B, разложение вклада ANC и P5½ на dev (arhitektor, Р7-ARH-B; потолок, просмотр (71)).

1) P5½ к F⁰ и к L: уровень (сдвиг на скользящее среднее ½·ln(L/F⁰) за 252 строки бумаги ≤ d — без y) против времени (отклонение от него).
2) ANC C7 к P5½: что даёт закрепление уровня за ядром (оператор S) и вес w.
3) Ошибки ln(y/F): дисперсия, корреляция F⁰ и L, член Йенсена.
4) Вклад P5½ к F⁰ и к L по PIT-терцилю расхождения |ln L − ln F⁰| (пороги — по прошлым датам бумаги).
5) Пул в уровнях (линейный пул) против пула в логарифмах — по тем же терцилям.
Запуск из корня копии: python3 -W ignore docs/otchety/gl3v/T4/C11/B/diag/b2_anc.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b_common as B  # noqa: E402

d = B.dev()
y, h = d["y"].to_numpy(), 5
lf0, ll, lx, p5, anc = (d[c].to_numpy() for c in ("lf0", "ll", "lx", "p5", "anc"))
dl = ll - lf0


def trail_mean(v, n=252, minp=60):
    s = pd.Series(v)
    return s.groupby(d["ticker"]).transform(lambda x: x.rolling(n, min_periods=minp).mean()).fillna(0.0).to_numpy()


def pit_tercile(v, minp=250):
    """Терциль v строки по прошлым значениям бумаги (строки < d); до minp строк — 1."""
    out = np.ones(len(v), int)
    for _, idx in d.groupby("ticker").indices.items():
        idx = np.asarray(idx)
        vv = v[idx]
        for j in range(minp, len(idx)):
            q1, q2 = np.quantile(vv[:j], [1 / 3, 2 / 3])
            out[idx[j]] = 0 if vv[j] <= q1 else (2 if vv[j] > q2 else 1)
    return out


def pr(name, alt, base, bn):
    print(B.fmt(B.row(d, y, base, alt, h, name, bn)))


print("## 1. P5½: уровень против времени")
print(B.HEAD)
m_dl = trail_mean(dl)
lev = lf0 + 0.5 * m_dl              # только уровень L: F⁰ + ½·(скользящее среднее ln L/F⁰)
tim = lf0 + 0.5 * (dl - m_dl)       # только время: уровень F⁰, отклонение ½·(ℓ − его среднее)
pr("L", ll, lf0, "F⁰")
pr("P5½", p5, lf0, "F⁰")
pr("P5½", p5, ll, "L")
pr("P5½-уровень (F⁰ + ½·m̄)", lev, lf0, "F⁰")
pr("P5½-время (F⁰ + ½·(ℓ − m̄))", tim, lf0, "F⁰")
pr("P5½ к уровню (вклад времени)", p5, lev, "P5½-ур.")
pr("ANC C7", anc, p5, "P5½")
pr("ANC C7", anc, lf0, "F⁰")
pr("P5½-время к ANC", tim, anc, "ANC")

print("\n## 2. ошибки u = ln y − ln F (dev 2017–2021)")
for nm, v in (("F⁰", lf0), ("L", ll), ("X", lx), ("P5½", p5), ("ANC", anc)):
    u = np.log(y) - v
    print(f"{nm}: mean {u.mean():+.4f} sd {u.std(ddof=1):.4f} ln mean(e^u) {np.log(np.exp(u).mean()):+.4f} "
          f"кв. 0.99 {np.quantile(u, 0.99):+.3f} доля u > 1 {np.mean(u > 1):.4f}")
uf, ul, ux = np.log(y) - lf0, np.log(y) - ll, np.log(y) - lx
print("корр. ошибок F⁰–L", round(np.corrcoef(uf, ul)[0, 1], 4), "F⁰–X", round(np.corrcoef(uf, ux)[0, 1], 4), "L–X", round(np.corrcoef(ul, ux)[0, 1], 4),
      "| sd ln(L/F⁰)", round(dl.std(ddof=1), 4), "кв. |ln L/F⁰| 0.5/0.9/0.99", np.round(np.quantile(np.abs(dl), [0.5, 0.9, 0.99]), 3))

print("\n## 3. по PIT-терцилю расхождения |ln L − ln F⁰| (Δ % к столбцу базы; 0 — малое, 2 — большое)")
ter = pit_tercile(np.abs(dl))
lin = np.log(0.5 * (np.exp(lf0) + np.exp(ll)))
for t in (0, 1, 2):
    mk = ter == t
    b0, bl, bp = B.m17v(d, lf0, mk), B.m17v(d, ll, mk), B.m17v(d, p5, mk)
    print(f"терциль {t}: строк {mk.sum()}; P5½ к F⁰ {100 * (1 - bp / b0):+.2f} %, к L {100 * (1 - bp / bl):+.2f} %; "
          f"линейный пул к P5½ {100 * (1 - B.m17v(d, lin, mk) / bp):+.2f} %; ANC к P5½ {100 * (1 - B.m17v(d, anc, mk) / bp):+.2f} %; "
          f"ln c* P5½ {np.log((y[mk] / np.exp(p5[mk])).mean()):+.3f}")

print("\n## 4. снимки веса ANC C7 (rfit) — по годам: среднее w")
import pickle  # noqa: E402

u7 = pickle.load(open(B.T4 / "T4C7H5.unit_h5_O.pkl", "rb"))
u7 = u7.get("u", u7)
rf = u7.get("rfit")
if isinstance(rf, (list, tuple)) and rf and isinstance(rf[0], dict):
    rf = pd.DataFrame(rf)
if isinstance(rf, pd.DataFrame):
    print(rf.columns.tolist())
    cols = [c for c in rf.columns if c.lower() in ("w", "theta", "lam", "won", "active", "d", "month")]
    print(rf[cols].head(3).to_string() if cols else rf.head(3).to_string())
else:
    print(type(rf), (list(rf.keys())[:10] if isinstance(rf, dict) else ""))
