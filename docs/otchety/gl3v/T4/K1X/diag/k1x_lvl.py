"""Р9-K1X, G1–G2: вклад строк гэпа и потолок «калибровка без строк гэпа» на dev h1 (только чтение; пишет `K1X_LVL.csv`, `K1X_LVL_YEARS.csv`).

Ряды: HGT (гибрид выпуска R11) и самостоятельные точные версии FIX h1 (HAR-J T1-FULL-FINAL КЛ1, XGBoost T2S5.S1 КЛ1, LightGBM T3c5.F2f), их слой K1s — из записанных dev-рядов `T4K1SH1.*`.
Строки гэпа — g² > 0 (строгий PIT K1s; для очистки обучения по парам t⁺ ≤ D условие выполнено всегда: гэп t⁺ ≤ D наступил, утверждение — не позже реестр − 10 дней < гэп).

DEC — доля М17 от строк гэпа до и после K1s.
LVL (PIT, переоценка 1 января Y по парам t⁺ < 1.1.Y, как `t4c7.walk.closed`; 2017 — множитель 1): множитель уровня базы F⁰ переносится с «все пары» на «пары без гэпа», затем K1s:
  P1 — m = Σw·y/F⁰ / Σw (w = 1/n_i), множитель m_без/m_все (оптимум QLIKE для общего множителя);
  P2 — форма КЛ1: exp(ē_без − ē_все + (s²_без − s²_все)/2), e = ln y − ln F⁰ (смещение среднего и дисперсии ошибок);
  P3 — P1 по бумаге (17 множителей).
ORA (in-sample на всём dev, верхняя граница любой перекалибровки уровня после K1s; подгонка на тех же данных): O1 — общий s; O2 — s по бумаге; O3 — s по бумаге и году.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import k1x_lib as K
from models_v2.gl3v.t4c2 import final as FN, rule as R

GRID = np.exp(np.linspace(np.log(0.80), np.log(1.25), 451))


def wmean(x, tk) -> float:
    s = pd.Series(np.asarray(x, float)).groupby(np.asarray(tk)).mean()
    return float(s.mean())


def pit_factors(d: pd.DataFrame, lb: np.ndarray, gap: np.ndarray, kind: str) -> np.ndarray:
    """Множитель уровня по строкам: для строк года Y — по парам t⁺ < 1.1.Y (без гэпа против всех)."""
    y, tk = d["y"].to_numpy(float), d["ticker"].to_numpy()
    yr, tp = d["date"].dt.year.to_numpy(), d["tp"].to_numpy("datetime64[ns]")
    ok = y > 0
    f = np.ones(len(d))
    for Y in range(2018, 2022):
        P = (tp < np.datetime64(f"{Y}-01-01")) & ok
        C = P & ~gap
        row = yr == Y
        if kind == "P1":
            f[row] = wmean((y / np.exp(lb))[C], tk[C]) / wmean((y / np.exp(lb))[P], tk[P])
        elif kind == "P2":
            e = np.log(np.where(ok, y, 1.0)) - lb
            f[row] = np.exp(e[C].mean() - e[P].mean() + (e[C].var(ddof=1) - e[P].var(ddof=1)) / 2)
        elif kind == "P3":
            r = y / np.exp(lb)
            for t in np.unique(tk):
                Pt, Ct = P & (tk == t), C & (tk == t)
                f[row & (tk == t)] = r[Ct].mean() / r[Pt].mean()
    return f


def best_scale(d, lb, g2, groups) -> np.ndarray:
    """In-sample s по группам строк (М17 сепарабельна по бумагам; внутри бумаги — по сетке), s применяется к F⁰, затем K1s."""
    out = np.zeros(len(d))
    y, ok = d["y"].to_numpy(float), d["y"].to_numpy(float) > 0
    for gk in np.unique(groups):
        m = (groups == gk) & ok
        losses = [K.qlike(y[m], K.k1s(lb[m] + np.log(s), g2[m])).mean() for s in GRID]
        out[groups == gk] = np.log(GRID[int(np.argmin(losses))])
    return out


def main() -> int:
    rows, yrows = [], []
    for name in K.SER:
        d = K.load(name)
        lb = d["lb0" if name == "HGT" else "lb_s0"].to_numpy(float)
        lk = d["lnf" if name == "HGT" else "lnf_s0"].to_numpy(float)
        g2 = d["g2"].to_numpy(float)
        gap = g2 > 0
        if not np.array_equal(K.k1s(lb, g2).view(np.int64), lk.view(np.int64)):
            raise RuntimeError(f"{name}: слой K1s не воспроизведён побитно")
        key = d[["date", "ticker", "tp", "y"]]
        mb, mk = K.m17(d, lb), K.m17(d, lk)
        fb, fk = FN.scores(key, lb)["m17"], FN.scores(key, lk)["m17"]
        print(f"REPRO {name}: М17 база {mb:.5f} (final.scores {fb:.5f}), + K1s {mk:.5f} ({fk:.5f}), строк гэпа {int(gap.sum())} из {len(d)} ({100 * gap.mean():.2f} %)"
              + (" ok" if abs(mb - fb) < 1e-12 and abs(mk - fk) < 1e-12 else " РАСХОЖДЕНИЕ"))
        shb, shk = K.m17(d, lb, gap) / mb, K.m17(d, lk, gap) / mk
        e = np.log(np.where(d["y"] > 0, d["y"], 1.0)) - lb
        print(f"DEC {name}: доля М17 от строк гэпа: база {100 * shb:.2f} %, + K1s {100 * shk:.2f} %; e = ln y − ln F⁰: среднее все {e.mean():+.4f} / без гэпа {e[~gap].mean():+.4f}, "
              f"дисперсия {e.var(ddof=1):.4f} / {e[~gap].var(ddof=1):.4f}; y/F⁰ на гэпе: среднее {np.mean(np.exp(e[gap])):.2f}")
        row = dict(series=name, m17_base=mb, m17_k1s=mk, n_gap=int(gap.sum()), share_gap_base_pct=100 * shb, share_gap_k1s_pct=100 * shk)
        for kind in ("P1", "P2", "P3"):
            f = pit_factors(d, lb, gap, kind)
            la = K.k1s(lb + np.log(f), g2)
            ma = K.m17(d, la)
            nb, worst, yl = K.years_better(d, lk, la)
            r1 = R.r1(key, 1, lk, la, lk, la)
            row |= {f"{kind}_m17": ma, f"{kind}_pct": K.pct(mk, ma), f"{kind}_p_dm": r1["p_dm"], f"{kind}_years": nb, f"{kind}_tick": r1["tickers_better"]}
            yrs = d["date"].dt.year.to_numpy()
            for Y in range(2018, 2022):
                yrows.append(dict(series=name, kind=kind, year=Y, factor=float(np.median(f[yrs == Y])), factor_min=float(f[yrs == Y].min()), factor_max=float(f[yrs == Y].max())))
            print(f"LVL {name} {kind}: М17 {ma:.5f}, Δ к + K1s {K.pct(mk, ma):+.3f} %, лет лучше {nb}/5 (по годам {', '.join(f'{x:+.2f}' for x in yl)}), бумаг лучше {r1['tickers_better']}/17, p DM {r1['p_dm']:.3f}; "
                  f"множитель 2018–2021: {', '.join(f'{np.median(f[yrs == Y]):.4f}' for Y in range(2018, 2022))}")
        tk = d["ticker"].to_numpy()
        for kind, grp in (("O1", np.zeros(len(d), int)), ("O2", tk), ("O3", np.char.add(tk.astype(str), d["date"].dt.year.astype(str).to_numpy()))):
            ls = best_scale(d, lb, g2, grp)
            ma = K.m17(d, K.k1s(lb + ls, g2))
            row |= {f"{kind}_m17": ma, f"{kind}_pct": K.pct(mk, ma)}
            print(f"ORA {name} {kind}: М17 {ma:.5f}, Δ к + K1s {K.pct(mk, ma):+.3f} % (in-sample, потолок); s: медиана {np.exp(np.median(ls)):.4f}, от {np.exp(ls.min()):.4f} до {np.exp(ls.max()):.4f}")
        rows.append(row)
    pd.DataFrame(rows).to_csv(K.OUT / "K1X_LVL.csv", index=False, float_format="%.6g")
    pd.DataFrame(yrows).to_csv(K.OUT / "K1X_LVL_YEARS.csv", index=False, float_format="%.6g")
    print(f"записано: {K.OUT / 'K1X_LVL.csv'}, {K.OUT / 'K1X_LVL_YEARS.csv'}; MDE dev h1 {K.MDE_H1} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
