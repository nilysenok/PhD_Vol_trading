"""К8-П1, пункт 2: «только по данным до даты прогноза» — порча данных в памяти и прогон функций листа st25_*.forecast (единственное место, где они вызываются).
Запуск: PYTHONDONTWRITEBYTECODE=1 python3 run_pit.py"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/docs/plany/xgb/proverki/k8")
import my_opora as M
from models_v2.gl3v.xgbtik import st25_k14 as K, st25_p2 as P2

COLS = ("f", "opora", "repl", "yakor", "pravilo", "n_par")
RAWC = ("rv", "jump", "rsv_neg", "volume", "close")


def lab(p, variant, h):
    return K.forecast(p, h, P2.extra(p) if variant == "p2" else None)[0]


def corrupt(p, lo, hi, mode, seed, targets_only=False):
    """Копия панели: значения с датой в [lo, hi) и цели с датой закрытия в [lo, hi) испорчены. mode: noise (логнормальный шум, дефекты цены), extreme (нули, NaN, ×1e6)."""
    rng = np.random.default_rng(seed)
    q = p.copy()
    md = ((q["date"] >= lo) & (q["date"] < hi)).to_numpy()
    if not targets_only:
        for c in RAWC:
            v = q[c].to_numpy(float).copy()
            if mode == "noise":
                v[md] = v[md] * np.exp(rng.normal(0, 1.5, md.sum()))
            else:
                k = rng.integers(0, 4, md.sum())
                x = v[md]
                v[md] = np.where(k == 0, 0.0, np.where(k == 1, np.nan, np.where(k == 2, x * 1e6, x * 1e-6)))
            q[c] = v
    for h in (1, 5, 22):
        mt = ((q[f"tp{h}"] >= lo) & (q[f"tp{h}"] < hi)).to_numpy()
        y = q[f"y{h}"].to_numpy(float).copy()
        y[mt] = y[mt] * np.exp(rng.normal(0, 1.5, mt.sum())) if mode == "noise" else np.where(rng.random(mt.sum()) < 0.5, 0.0, y[mt] * 1e6)
        q[f"y{h}"] = y
    return q


def eq(a, b, m):
    out = {}
    for c in COLS:
        x, y = a[c].to_numpy()[m], b[c].to_numpy()[m]
        out[c] = bool(np.array_equal(x, y, equal_nan=True)) if x.dtype.kind == "f" else bool(np.array_equal(x, y))
    return out


def main():
    p = M.load_panel()
    FAR = pd.Timestamp("2100-01-01")
    base = {(v, h): lab(p, v, h) for v in ("p1", "p2") for h in (1, 5, 22)}
    print("ПРЯМАЯ ПРОВЕРКА: порча всего с даты C (значения date >= C и цели tp >= C), строки date < C должны быть побитно прежними")
    tot = bad = 0
    for cut in ("2019-01-01", "2019-06-03"):
        C = pd.Timestamp(cut)
        for mode, seed in (("noise", 11), ("noise", 12), ("extreme", 13)):
            q = corrupt(p, C, FAR, mode, seed)
            nd = int((q[list(RAWC)].to_numpy(float) != p[list(RAWC)].to_numpy(float)).any(axis=1).sum())
            for v in ("p1", "p2"):
                for h in (1, 5, 22):
                    r = lab(q, v, h)
                    m = (p["date"] < C).to_numpy()
                    e = eq(base[(v, h)], r, m)
                    chg = int(((~np.isclose(base[(v, h)]["f"].to_numpy(), r["f"].to_numpy(), rtol=0, atol=0, equal_nan=True)) & ~m).sum())
                    tot += 1
                    bad += not all(e.values())
                    print(f"C={cut} {mode}/{seed} {v} h{h}: строк до C {int(m.sum())}, все столбцы побитно равны: {all(e.values())}; изменено строк с даты C: {chg} из {int((~m).sum())}; испорчено строк панели: {nd}")
    print(f"ИТОГ прямой: прогонов {tot}, с расхождением до C: {bad}")
    print()
    print("ОБРАТНАЯ ПРОВЕРКА: порча данных одного года Y (значения и цели с tp в Y) меняет опору строк последующих лет")
    y17 = corrupt(p, pd.Timestamp("2017-01-01"), pd.Timestamp("2018-01-01"), "noise", 21)
    for v in ("p1", "p2"):
        for h in (1, 5, 22):
            r = lab(y17, v, h)
            b = base[(v, h)]
            row = []
            for yy in (2016, 2017, 2018, 2019, 2020):
                m = (p["date"].dt.year == yy).to_numpy()
                d = ~np.isclose(b["f"].to_numpy()[m], r["f"].to_numpy()[m], rtol=0, atol=0, equal_nan=True)
                row.append(f"{yy}: {int(d.sum())}/{int(m.sum())}")
            print(f"порча 2017, {v} h{h}: изменённых строк по годам — " + "; ".join(row))
    print("Только цели, закрытые в 2018 (признаки не тронуты): опора 2019 должна измениться (пары декабря 2017 входят в обучение якоря 2019), опора 2018 и раньше — нет")
    t18 = corrupt(p, pd.Timestamp("2018-01-01"), pd.Timestamp("2019-01-01"), "noise", 22, targets_only=True)
    for v in ("p1", "p2"):
        for h in (1, 5, 22):
            r = lab(t18, v, h)
            b = base[(v, h)]
            row = []
            for yy in (2017, 2018, 2019, 2020):
                m = (p["date"].dt.year == yy).to_numpy()
                d = ~np.isclose(b["f"].to_numpy()[m], r["f"].to_numpy()[m], rtol=0, atol=0, equal_nan=True)
                row.append(f"{yy}: {int(d.sum())}/{int(m.sum())}")
            print(f"цели 2018, {v} h{h}: " + "; ".join(row))


main()
