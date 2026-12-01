"""Р9-K1X, G3 (дополнение): переобучение линейной компоненты без строк гэпа — прокси HAR (log-HAR-RV с последним скачком), панельный МНК по 17 бумагам, переоценка 1 января Y по парам t⁺ < 1.1.Y,
поправка уровня КЛ1 = exp(s²/2) по остаткам пула. Это не боевая HAR-J (`t1`), а её упрощённый аналог: показывает порядок эффекта «цель загрязнена гэпом» для МНК по ln RV (пишет `K1X_HAR.csv`).
Варианты: A — все пары; C — пары гэпа исключены из МНК и из КЛ1; Ck — только из КЛ1. Строки гэпа пула — g² > 0 по строгому набору K1s (`t4k1s.calc.scope_inputs`), гэп t⁺ < 1.1.Y наступил до переоценки (PIT по построению).
Оценка — dev 2017–2021 (годы с пулом ≥ 252 дат), ряд + K1s; М17 по строкам ключа K1s.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import k1x_lib as K
from models_v2.gl3v.common import data as D
from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1s import calc as KS

FEAT = ["rv_d0", "rv_w0", "rv_m0"]


def design(p: pd.DataFrame) -> np.ndarray:
    x = [np.log(np.maximum(p[c].to_numpy(float), 1e-12)) for c in FEAT]
    j = np.log1p(np.maximum(p["jump"].fillna(0.0).to_numpy(float), 0.0) / np.maximum(p["rv_d0"].to_numpy(float), 1e-12))
    return np.column_stack([np.ones(len(p))] + x + [j])


def main() -> int:
    pan = D.load("dev")
    p = D.pairs(pan, 1).reset_index(drop=True)
    p = p[(p["y"] > 0) & np.isfinite(design(p)).all(axis=1)].reset_index(drop=True)
    X = KS.scope_inputs("dev")
    g2 = EV.g2_rows(p[["date", "ticker", "tp"]], X["strict"], X["close"])
    print(f"пары h1 dev: {len(p)}, даты {p['date'].min().date()} … {p['tp'].max().date()}; строк гэпа {int((g2 > 0).sum())} (в 2017–2021: {int(((g2 > 0) & (p['date'].dt.year >= 2017)).sum())})")
    Z, ly = design(p), np.log(p["y"].to_numpy(float))
    tp, yr, gap = p["tp"].to_numpy("datetime64[ns]"), p["date"].dt.year.to_numpy(), g2 > 0
    out = {k: np.full(len(p), np.nan) for k in ("A", "C", "Ck")}
    info = []
    for Y in range(2017, 2022):
        P = tp < np.datetime64(f"{Y}-01-01")
        nd = len(np.unique(p["date"].to_numpy()[P]))
        if nd < 252:
            print(f"{Y}: пул {nd} дат < 252 — год не оценивается")
            continue
        row = yr == Y
        for k in out:
            Pf = P & ~gap if k == "C" else P
            Pk = P & ~gap if k in ("C", "Ck") else P
            b = np.linalg.lstsq(Z[Pf], ly[Pf], rcond=None)[0]
            e = ly[Pk] - Z[Pk] @ b
            out[k][row] = Z[row] @ b + e.var(ddof=1) / 2
            info.append(dict(year=Y, variant=k, n_pool=int(Pf.sum()), n_gap_pool=int((P & gap).sum()), b=b.round(4).tolist(), kl1=float(np.exp(e.var(ddof=1) / 2))))
    ev = p[["date", "ticker", "tp", "y"]]
    keep = np.isfinite(out["A"])
    ev, g = ev[keep].reset_index(drop=True), g2[keep]
    yrs = sorted(set(ev["date"].dt.year))
    rows = []
    base_k = K.k1s(out["A"][keep], g)
    mb, mk = K.m17(ev, out["A"][keep]), K.m17(ev, base_k)
    for k in out:
        la = K.k1s(out[k][keep], g)
        ma, mr = K.m17(ev, la), K.m17(ev, out[k][keep])
        nb, worst, yl = K.years_better(ev, base_k, la)
        rows.append(dict(variant=k, years=f"{yrs[0]}–{yrs[-1]}", m17_raw=mr, m17_k1s=ma, pct_vs_A_k1s=K.pct(mk, ma), pct_raw_vs_A=K.pct(mb, mr), years_better=nb))
        print(f"HAR {k}: М17 {yrs[0]}–{yrs[-1]} без K1s {mr:.5f} ({K.pct(mb, mr):+.3f} % к A), + K1s {ma:.5f} ({K.pct(mk, ma):+.3f} % к A + K1s; по годам {', '.join(f'{x:+.2f}' for x in yl if x == x)})")
    for r in info:
        print(f"  {r['year']} {r['variant']}: пул {r['n_pool']}, гэп в пуле {r['n_gap_pool']}, b {r['b']}, КЛ1 {r['kl1']:.4f}")
    pd.DataFrame(rows).to_csv(K.OUT / "K1X_HAR.csv", index=False, float_format="%.6g")
    print(f"записано: {K.OUT / 'K1X_HAR.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
