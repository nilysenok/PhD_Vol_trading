"""Р9-K1X, G3: переобучение верхней обучаемой компоненты гибрида h1 (деревья HGT над HH½, `t4c12.walk12`) без строк гэпа; dev, только чтение (пишет `K1X_HGT.csv`, `K1X_HGT_TREES.csv`).

Путь — копия `walk12.walk_g` (переоценка 1 января Y, пул t⁺ < 1.1.Y, блоки `t4c7.walk.blocks_of` с эмбарго h = 1, правило `walk10.decide_mean`, веса 1/n_i, `walk12._pred` и `GBM_P` без изменений) с одним добавлением:
маски строк обучения и валидации. Блоки строятся по тем же датам пула, затем из T_b, V_b и итогового пула убираются строки гэпа (вариант). V0 (без масок) обязан совпасть с HGT выпуска побитно.
Строки гэпа — g² > 0 записанного ряда K1s (строгий PIT); в пуле года Y все такие строки имеют t⁺ < 1.1.Y, т.е. гэп наступил до переоценки — очистка PIT по построению (мутант «пара t⁺ ≥ D очищена» здесь невозможен: пул по `W.closed`).
Варианты: V0 — как выпуск; V1 — без строк гэпа в T_b, V_b и пуле; V1t — только в обучении (T_b и пул); V1v — только в валидации (выбор числа деревьев); V2 — цель обучения y − g² на строках гэпа (не меньше 0,1·y), валидация по y без строк гэпа.
Оценка — М17 dev ряда + K1s (слой поверх, как в K1s) против HGT + K1s; рядом — без K1s.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import k1x_lib as K
from models_v2.gl3v.t4c10 import walk10 as WK10
from models_v2.gl3v.t4c12 import kadr12 as K12, ser12 as SE, walk12 as WK
from models_v2.gl3v.t4c2 import rule as R
from models_v2.gl3v.t4c7 import walk as W

VARIANTS = {"V0": dict(tr=False, va=False, yc=False), "V1": dict(tr=True, va=True, yc=False), "V1t": dict(tr=True, va=False, yc=False),
            "V1v": dict(tr=False, va=True, yc=False), "V2": dict(tr=False, va=True, yc=True)}


def walk_masked(fr: dict, X, gap: np.ndarray, g2: np.ndarray, tr: bool, va: bool, yc: bool) -> tuple:
    d, tp, tk, y, off = (np.asarray(fr[k]) for k in ("d", "tp", "tk", "y", "b0"))
    off = off.astype(float)
    X = np.asarray(X)
    yt = np.where(gap, np.maximum(y - g2, 0.1 * y), y) if yc else y
    keep = (lambda I: I[~gap[I]])
    eta, snaps = off.copy(), []
    keys = tuple(1.0 / n for n in WK.TREES)
    for Y in SE.years_of(fr):
        P = W.closed(tp, np.datetime64(f"{Y}-01-01"))
        nd = len(np.unique(d[P]))
        snap = dict(year=int(Y), active=False, point=0.0, n_gap_pool=int(gap[P].sum()), G={k: [] for k in keys})
        snaps.append(snap)
        if nd < WK10.MIN_DATES:
            continue
        snap["active"] = True
        for T, V in W.blocks_of(d, tp, P, W.RSpec(embargo=fr["h"])):
            T = keep(T) if tr else T
            V = keep(V) if va else V
            base = W.m17(y[V], off[V], tk[V])
            out = WK._pred(X, tk, off, yt, T, WK.TREES, WK.GBM_P)
            for k, c in zip(keys, WK.TREES):
                snap["G"][k].append(W.m17(y[V], out[c][V], tk[V]) - base)
        key, w = WK10.decide_mean(snap["G"], keys, W.RSpec().rule_k)
        if key:
            n = WK.TREES[keys.index(key)]
            te = WK10._year_rows(d, Y)
            snap["point"] = float(n)
            PP = keep(P) if tr else P
            eta[te] = WK._pred(X, tk, off, yt, PP, (n,), WK.GBM_P)[n][te]
    return eta, snaps


def main() -> int:
    t0 = time.time()
    fr = K12.frame1("dev")
    s = K.load("HGT")
    key = fr["key"][["date", "ticker"]].assign(date=lambda x: pd.to_datetime(x["date"]))
    m = key.merge(s, on=["date", "ticker"], how="left", validate="one_to_one")
    if m["lb0"].isna().any() or not np.allclose(m["y"].to_numpy(float), np.asarray(fr["y"], float), rtol=1e-12, atol=0):
        raise RuntimeError("ключ кадра C12 ≠ ряду K1s")
    lb, lk, g2 = (m[c].to_numpy(float) for c in ("lb0", "lnf", "g2"))
    gap = g2 > 0
    X = np.column_stack([fr["x13"], fr["l5"]])
    ev = m[["date", "ticker", "tp", "y"]]
    mk, mb = K.m17(ev, lk), K.m17(ev, lb)
    print(f"кадр C12 dev: {len(ev)} строк, строк гэпа {int(gap.sum())}; HGT {mb:.5f}, HGT + K1s {mk:.5f} ({time.time() - t0:.0f} с)")
    rows, trees = [], []
    for nm, kw in VARIANTS.items():
        t1 = time.time()
        eta, sn = walk_masked(fr, X, gap, g2, **kw)
        if nm == "V0":
            same = np.array_equal(np.ascontiguousarray(eta).view(np.int64), np.ascontiguousarray(lb).view(np.int64))
            print(f"V0 bitwise {'ok' if same else 'РАСХОЖДЕНИЕ'}: max |Δ ln F| к HGT выпуска {np.abs(eta - lb).max():.3e}")
            if not same:
                raise RuntimeError("V0 ≠ HGT выпуска: путь диагностики не боевой")
        la = K.k1s(eta, g2)
        ma, mr = K.m17(ev, la), K.m17(ev, eta)
        nb, worst, yl = K.years_better(ev, lk, la)
        r1 = R.r1(ev, 1, lk, la, lk, la)
        pts = {sn_["year"]: sn_["point"] if sn_["active"] else None for sn_ in sn}
        for sn_ in sn:
            trees.append(dict(variant=nm, year=sn_["year"], active=sn_["active"], trees=sn_["point"], n_gap_pool=sn_["n_gap_pool"],
                              g_mean={k: float(np.mean(v)) for k, v in sn_["G"].items() if v}.__repr__()))
        rows.append(dict(variant=nm, m17_k1s=ma, pct_vs_hgt_k1s=K.pct(mk, ma), m17_raw=mr, pct_raw_vs_hgt=K.pct(mb, mr), years_better=nb, year_worst_pct=worst,
                         tickers_better=r1["tickers_better"], p_dm=r1["p_dm"], max_abs_dlnf=float(np.abs(eta - lb).max())))
        print(f"{nm}: + K1s {ma:.5f}, Δ к HGT + K1s {K.pct(mk, ma):+.3f} % (по годам {', '.join(f'{x:+.2f}' for x in yl)}), бумаг лучше {r1['tickers_better']}/17, p DM {r1['p_dm']:.3f}; "
              f"без K1s {mr:.5f} ({K.pct(mb, mr):+.3f} %); деревья по годам {pts}; max |Δ ln F| {np.abs(eta - lb).max():.3f} ({time.time() - t1:.0f} с)")
    pd.DataFrame(rows).to_csv(K.OUT / "K1X_HGT.csv", index=False, float_format="%.6g")
    pd.DataFrame(trees).to_csv(K.OUT / "K1X_HGT_TREES.csv", index=False, float_format="%.6g")
    print(f"записано: {K.OUT / 'K1X_HGT.csv'}, {K.OUT / 'K1X_HGT_TREES.csv'}; MDE dev h1 {K.MDE_H1} % ({time.time() - t0:.0f} с)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
