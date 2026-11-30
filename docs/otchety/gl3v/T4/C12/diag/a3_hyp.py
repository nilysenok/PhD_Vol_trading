"""C12, А3 (dev, потолок): кандидаты гипотез C12, отличные от отвергнутых.

(1) HGM — деревья HG-типа с экономическими ограничениями монотонности (LightGBM `monotone_constraints`):
    знаки объявлены до счёта по экономике, не по данным: rn1, rn5, rn22 → −1 (падение цены повышает волатильность, рычаг);
    vol22, vol250 → +1 (поток информации); neg_sh → +1 (доля отрицательной полудисперсии); остальные 0 (HGMa, 13 признаков)
    или только эти 6 признаков, все ограничены (HGMb). Опоры: h1 HH½ (сравнение с HG), h5 F5c, h22 HS22.
(2) HGB — HG с бэггингом зёрен (seed 42…46, геометрическое среднее; R выбирает число деревьев по среднему зёрен) — h1.
(3) HGm — HG с помесячной переподгонкой (число деревьев — точка R года, деревья переобучаются на пуле t⁺ < D каждого месяца) — h1.
(4) Упрощение по (42): F5c с L = `T3S4.h5.S1` вместо `T3S2.R2`; HS22 с X = `T2S4.Kc` вместо `T2S2.K3`
    (потеря М17 dev точечно и верхняя граница одностороннего 90 % интервала блочного бутстрапа по датам, B = 2000).
Все ряды — вне выборки 2018–2021 по годам (2017 — опора), мини-R `e1_resid.walk` с теми же блоками и эмбарго h.
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import c12_common as K

sys.path.insert(0, str(K.ROOT / "docs/otchety/gl3v/T4/C10/diag"))
import e1_resid as E  # noqa: E402

HG13 = ["r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"]
MONO = {"rn1": -1, "rn5": -1, "rn22": -1, "vol22": 1, "vol250": 1, "neg_sh": 1}
HGMB = list(MONO)


def walk_p(key, y, off, X, h, params, seeds=(42,)):
    """Как E.walk(kind='gbm'), но с параметрами LightGBM и средним ln-поправки по зёрнам."""
    tk, tp, dt = key["ticker"].to_numpy(), key["tp"].to_numpy(), key["date"].to_numpy()
    eta, pts = off.copy(), {}

    def boost(tr, n):
        out = []
        for sd in seeds:
            ds = lgb.Dataset(X[tr], y[tr], weight=E.wts(tk[tr]), init_score=off[tr], free_raw_data=False)
            out.append(lgb.train(params | {"seed": sd}, ds, num_boost_round=n))
        return out

    def pred(bs, n):
        return off + np.clip(np.mean([b.predict(X, num_iteration=n, raw_score=True) for b in bs], axis=0), -E.CLIP, E.CLIP)

    for Y in E.YEARS:
        pool = tp < np.datetime64(f"{Y}-01-01")
        te = (dt >= np.datetime64(f"{Y}-01-01")) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        bl = E.blocks(key, pool, h)
        if bl is None:
            pts[Y] = "0"
            continue
        gains = {c: [] for c in E.TREES}
        for t, v in bl:
            base = E.m17m(key, y, off, v)
            bs = boost(t, max(E.TREES))
            for c in E.TREES:
                gains[c].append(base - E.m17m(key, y, pred(bs, c), v))
        ok = [c for c in E.TREES if sum(g > 0 for g in gains[c]) >= 2]
        if not ok:
            pts[Y] = "0"
            continue
        best = max(ok, key=lambda c: (np.mean(gains[c]), -E.TREES.index(c)))
        eta[te] = pred(boost(pool, best), best)[te]
        pts[Y] = f"{best:g}"
    return eta, pts


def walk_monthly(key, y, off, X, h, pts):
    """HGm: точка R года (из pts), деревья переобучаются помесячно на пуле t⁺ < D (D — первый день месяца)."""
    tk, tp, dt = key["ticker"].to_numpy(), key["tp"].to_numpy(), key["date"].to_numpy()
    eta = off.copy()
    per = pd.to_datetime(key["date"]).dt.to_period("M").to_numpy()
    for P in sorted(set(per)):
        Y = P.year
        if Y not in pts or pts[Y] == "0":
            continue
        n = int(pts[Y])
        rows = per == P
        pool = tp < np.datetime64(P.start_time)
        ds = lgb.Dataset(X[pool], y[pool], weight=E.wts(tk[pool]), init_score=off[pool], free_raw_data=False)
        b = lgb.train(E.GBM_P, ds, num_boost_round=n)
        eta[rows] = off[rows] + np.clip(b.predict(X[rows], raw_score=True), -E.CLIP, E.CLIP)
    return eta


def boot_upper(key, l_alt, l_base, h, B=2000, seed=0):
    """(42)(б): верхняя граница одностороннего 90 % интервала относительной потери М17 (alt к base), блоки по датам."""
    dates = np.sort(key["date"].unique())
    T = len(dates)
    L = h - 1 + int(np.ceil(4 * (T / 100) ** (2 / 9)))
    di = pd.Index(dates).get_indexer(key["date"])
    tk = key["ticker"].to_numpy()
    ut = np.unique(tk)
    ti = pd.Index(ut).get_indexer(tk)
    sa = np.zeros((T, len(ut)))
    sb = np.zeros((T, len(ut)))
    n = np.zeros((T, len(ut)))
    np.add.at(sa, (di, ti), l_alt)
    np.add.at(sb, (di, ti), l_base)
    np.add.at(n, (di, ti), 1)
    rng = np.random.default_rng(seed)
    out = []
    nb = int(np.ceil(T / L))
    for _ in range(B):
        st = rng.integers(0, T - L + 1, nb)
        idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:T]
        a, b, c = sa[idx].sum(0), sb[idx].sum(0), n[idx].sum(0)
        ok = c > 0
        out.append((a[ok] / c[ok]).mean() / (b[ok] / c[ok]).mean() - 1)
    return 100 * float(np.quantile(out, 0.9))


def main(hs=(1, 5, 22)):
    t0 = time.time()
    for h in hs:
        key, s = K.frame(h)
        m, _ = E.build_features(h, key[["date", "ticker", "tp", "y"]])
        y = key["y"].to_numpy(float)
        oos = key["date"].dt.year.isin(E.YEARS).to_numpy()
        X13 = m[HG13].to_numpy(float)
        XB = m[HGMB].to_numpy(float)
        pa = E.GBM_P | {"monotone_constraints": [MONO.get(c, 0) for c in HG13]}
        pb = E.GBM_P | {"monotone_constraints": [MONO[c] for c in HGMB]}
        opor = {1: "HH½", 5: "F", 22: "F"}[h]
        off = s[opor]
        on = {1: "HH½", 5: "F5c", 22: "HS22"}[h]
        print(f"\n## h = {h}: строк {len(key)}; опора {on}")
        print("ряд | опора | М17 | Δ % к опоре | SE % | MDE % | p | лет лучше из 4 | R²_u | точка R по годам")
        res = {}
        for nm, X, p in (("HGMa (13, монотонность 6)", X13, pa), ("HGMb (6, все монотонны)", XB, pb)):
            eta, pts = walk_p(key, y, off, X, h, p)
            E.line(f"{nm} над {on}", on, key, y, off, eta, oos, h, pts)
            Xp = np.column_stack([K.shift_sessions(key, X[:, j]) for j in range(X.shape[1])])
            etap, ptsp = walk_p(key, y, off, Xp, h, p)
            E.line(f"{nm}, плацебо 252 над {on}", on, key, y, off, etap, oos, h, ptsp)
            res[nm] = eta
            print("   весь dev: " + K.fmt(K.row(key, y, off, eta, h, nm, on)))
        if h == 1:
            hg = s["F"]
            for nm in res:
                print("   к HG: " + K.fmt(K.row(key, y, hg, res[nm], h, nm, "HG")))
            etab, ptsb = walk_p(key, y, off, X13, h, E.GBM_P, seeds=(42, 43, 44, 45, 46))
            E.line("HGB (HG, 5 зёрен) над HH½", on, key, y, off, etab, oos, h, ptsb)
            print("   к HG: " + K.fmt(K.row(key, y, hg, etab, h, "HGB", "HG")))
            _, pts42 = E.walk(key, y, off, X13, h, "gbm")
            etam = walk_monthly(key, y, off, X13, h, pts42)
            E.line("HGm (HG, помесячная переподгонка) над HH½", on, key, y, off, etam, oos, h, pts42)
            print("   к HG: " + K.fmt(K.row(key, y, hg, etam, h, "HGm", "HG")))
        if h == 5:
            hh = K.other("T4C8H1.unit_h1_O.pkl", "HH½", key)
            l4 = K.r9("L5.S4S1", key)["lf"]
            alt = 2 / 3 * (0.5 * s["F0"] + 0.5 * l4) + hh / 3
            la, lb = K.qlike(y, alt), K.qlike(y, s["F"])
            print(f"   (42) F5c[L=S4.S1] к F5c: потеря {100 * (K.m17(key, la) / K.m17(key, lb) - 1):+.3f} %, "
                  f"верхняя граница 90 % {boot_upper(key, la, lb, h):+.3f} %")
            print("   " + K.fmt(K.row(key, y, s["F"], alt, h, "F5c[L=S4.S1]", "F5c")))
        if h == 22:
            p5 = K.other("T4C8H5.unit_h5_O.pkl", "P5½", key)
            kc = K.r9("X22.Kc", key)["lf"]
            alt = 2 / 3 * (0.5 * kc + 0.5 * s["L"]) + p5 / 3
            la, lb = K.qlike(y, alt), K.qlike(y, s["F"])
            print(f"   (42) HS22[X=Kc] к HS22: потеря {100 * (K.m17(key, la) / K.m17(key, lb) - 1):+.3f} %, "
                  f"верхняя граница 90 % {boot_upper(key, la, lb, h):+.3f} %")
            print("   " + K.fmt(K.row(key, y, s["F"], alt, h, "HS22[X=Kc]", "HS22")))
        print(f"[{time.time() - t0:.0f} с]")
    print("OK a3")


if __name__ == "__main__":
    sys.exit(main(tuple(int(a) for a in sys.argv[1:]) or (1, 5, 22)))
