"""C8 диагностика 2 (arhitektor, Р6-ARH8, (71)): каналы C7 (X, L, M = √(X·L) по FIX) против ядра и ступеней — оракулы постоянного веса на dev.

Каналы берутся из кадра C7 `models_v2.gl3v.t4c7.inputs.frame(h, "dev")` (только чтение, sha рядов сверяется модулем), ряды ступеней — из единиц C7.
Также: оракул веса по году для пары B0 → LIN h1 (верхняя граница переменного во времени доверия). Пишет только stdout.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C8/diag/d2_chan.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models_v2.gl3v.t4c7 import inputs as IN  # noqa: E402
import d1_mix as D  # noqa: E402  (функции m17, qlike, dm, oracle_w; модуль при импорте печатает свой отчёт — см. ниже)


def frame_aligned(h):
    u7 = pickle.load(open(D.T4 / f"T4C7H{h}.unit_h{h}_O.pkl", "rb"))
    k = u7["key"].reset_index(drop=True)
    fr = IN.frame(h, "dev").reset_index(drop=True)
    m = k.merge(fr, left_on=["date", "ticker", "tp"], right_on=["date", "ticker", "tp"], how="left", suffixes=("", "_fr"))
    assert len(m) == len(k) and m["lk"].notna().all(), "кадр C7 не покрывает ключ единицы"
    assert np.allclose(m["y"], m["y_fr"]), "y кадра ≠ y единицы"
    s = {n: D.as_ln(v) for n, v in u7["series"].items()}
    assert np.allclose(m["lk"].to_numpy(), s["F0"], atol=1e-12), "ln F⁰ кадра ≠ F0 единицы"
    s["Xc"], s["Lc"] = m["lx"].to_numpy(), m["ll"].to_numpy()
    s["Mc"] = 0.5 * (s["Xc"] + s["Lc"])
    return k, s


def pair(k, s, a, b, h):
    y = k["y"].to_numpy()
    base = D.m17(k, D.qlike(y, s[a]))
    w, v = D.oracle_w(k, y, s[a], s[b])
    dates = pd.to_datetime(k["date"])
    half = (dates <= dates.drop_duplicates().sort_values().iloc[k["date"].nunique() // 2]).to_numpy()
    w1, _ = D.oracle_w(k, y, s[a], s[b], half)
    w2, _ = D.oracle_w(k, y, s[a], s[b], ~half)
    hp = np.where(half, (1 - w2) * s[a] + w2 * s[b], (1 - w1) * s[a] + w1 * s[b])
    vh = D.m17(k, D.qlike(y, hp))
    r = D.dm(k, D.qlike(y, hp), D.qlike(y, s[a]), h)
    print(f"  {a} → {b}: М17 {a} {base:.6f}, {b} {D.m17(k, D.qlike(y, s[b])):.6f}; оракул w* {w:.2f} {100 * (1 - v / base):+.2f} %; "
          f"(б-П) w {w1:.2f}/{w2:.2f} {100 * (1 - vh / base):+.2f} %, SE {r['se_pct']:.3f} %, MDE {r['mde_pct']:.2f} %, p {r['p']:.4f}")


def per_year(k, s, a, b):
    y = k["y"].to_numpy()
    years = pd.to_datetime(k["date"]).dt.year.to_numpy()
    out = np.empty(len(y))
    for yr in sorted(set(years)):
        m = years == yr
        w, _ = D.oracle_w(k, y, s[a], s[b], m)
        out[m] = (1 - w) * s[a][m] + w * s[b][m]
    base = D.m17(k, D.qlike(y, s[a]))
    v = D.m17(k, D.qlike(y, out))
    print(f"  оракул веса по году {a} → {b}: М17 {v:.6f}, {100 * (1 - v / base):+.2f} % к {a}")


for h in (1, 5, 22):
    k, s = frame_aligned(h)
    print(f"\n######## h = {h} (каналы кадра C7)")
    for a, b in [("F0", "Xc"), ("F0", "Lc"), ("F0", "Mc"), ("ANC", "Lc"), ("ANC", "Mc")]:
        pair(k, s, a, b, h)
    if h == 1:
        for a, b in [("B0", "Mc"), ("B0", "LIN"), ("LIN", "Mc")]:
            pair(k, s, a, b, h)
        per_year(k, s, "B0", "LIN")
        # только строки, где ступени C7 активны (с первого D = 2018-02-01)
        act = (pd.to_datetime(k["date"]) >= "2018-02-01").to_numpy()
        ka = k[act]
        sa = {n: v[act] for n, v in s.items()}
        print("  строки с 2018-02-01:")
        pair(ka.reset_index(drop=True), sa, "B0", "LIN", h)
    if h == 22:
        for a, b in [("B0", "Mc"), ("B0", "ANC")]:
            pair(k, s, a, b, h)
