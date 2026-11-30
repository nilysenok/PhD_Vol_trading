"""C10, диагностика Е2 (потолок, dev): прогноз h5 и h22 прямой против итерированного (агрегация h1-компонент) и впрыск
ML-поправки h1 в рекурсию ядра.

Модели (одно семейство, чтобы сравнение «прямой против итерированного» было честным; Marcellino–Stock–Watson 2006):
- HAR-RV в логарифмах, наклоны общие для 17 бумаг, свободные члены бумаг; регрессоры дня d: ln RV_d, ln RV^w_d (5 сессий, вкл. d),
  ln RV^m_d (22 сессии); переоценка раз в год Y по парам с t⁺ < 1.1.Y (закрытые), история панели с 2014 года;
- DIR_h — прямая регрессия ln RV_{d+h}; ITER_h — модель h1, проитерированная h шагов: окно 22 уровней RV, шаг k даёт
  ln f_k, в окно кладётся уровень exp(ln f_k + ½ s²₁) (s²₁ — дисперсия остатка h1 на пуле), RV^w и RV^m пересчитываются;
- INJ_h — то же, но шаг 1 = гибрид h1 HH½ (C8, ряд дня d; уровень exp(ln HH½)), шаги 2…h — рекурсия ядра;
- уровень каждой модели — QLIKE-оптимальная константа c_Y = ln Σ w·y/F (в выборке пула года, веса 1/n_бумаги).
Сравнение на строках ключа KAL h (dev 2017–2021), DM — STAT_CARD (`c9_common.dm`). Пишет только stdout.
"""
from __future__ import annotations

import sys
import warnings

import c10_common as K
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
YEARS = (2017, 2018, 2019, 2020, 2021)


def panel_rv():
    p = K.panel()[["date", "ticker", "rv"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    bad = ~(p["rv"] > 0)
    print("RV ≤ 0 или NaN в панели (регрессоры):", int(bad.sum()), "→ последнее положительное бумаги (Д4, как T1/S/S_CARD.md)")
    p["rvx"] = p["rv"].where(~bad).groupby(p["ticker"]).ffill()
    return p


def windows(p):
    """Окно 22 последних уровней RV (вкл. d) по строке панели; NaN, если истории < 22."""
    W = np.full((len(p), 22), np.nan)
    for _, idx in p.groupby("ticker", sort=False).indices.items():
        idx = np.asarray(idx)
        r = p["rvx"].to_numpy()[idx]
        for j in range(21, len(idx)):
            W[idx[j]] = r[j - 21: j + 1]
    return W


def regs(W):
    return np.column_stack([np.log(W[:, -1]), np.log(W[:, -5:].mean(1)), np.log(W[:, -22:].mean(1))])


def target(p, h):
    g = p.groupby("ticker", sort=False)
    y = g["rv"].shift(-h).to_numpy()
    return np.where(y > 0, y, np.nan), g["date"].shift(-h).to_numpy()


def fit(X, yl, tk, tr):
    """Наклоны общие, свободные члены бумаг (внутригрупповая МНК). Возвращает (b, a_i, s²)."""
    Xd, yd = X[tr].copy(), yl[tr].copy()
    t = tk[tr]
    mu_x, mu_y = {}, {}
    for s in np.unique(t):
        r = t == s
        mu_x[s], mu_y[s] = Xd[r].mean(0), yd[r].mean()
        Xd[r] -= mu_x[s]
        yd[r] -= mu_y[s]
    b = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    a = {s: mu_y[s] - mu_x[s] @ b for s in mu_x}
    res = yd - Xd @ b
    return b, a, float(res.var(ddof=X.shape[1] + 1))


def iterate(W0, b, a_vec, s2, h, first=None):
    W = W0.copy()
    lnf = None
    for k in range(1, h + 1):
        lnf = a_vec + regs(W) @ b
        lev = np.exp(lnf + 0.5 * s2)
        if k == 1 and first is not None:
            ok = np.isfinite(first)
            lnf = np.where(ok, first - 0.5 * s2, lnf)
            lev = np.where(ok, np.exp(first), lev)
        W = np.column_stack([W[:, 1:], lev])
    return lnf


def cal(y, lnf, tk, tr):
    w = pd.Series(tk[tr]).map(pd.Series(tk[tr]).value_counts()).to_numpy()
    w = 1.0 / w
    ok = np.isfinite(lnf[tr]) & np.isfinite(y[tr])
    r = (y[tr] / np.exp(lnf[tr]))[ok]
    r = np.minimum(r, np.quantile(r, 0.99))  # как c_T процедуры R (Q₀,₉₉): хвост одной пары не задаёт уровень
    return float(np.log(np.sum(w[ok] * r) / w[ok].sum()))


def forecasts(h, p, W, hh1):
    tk = p["ticker"].to_numpy()
    dt = p["date"].to_numpy()
    X = regs(W)
    y1, tp1 = target(p, 1)
    yh, tph = target(p, h)
    out = {k: np.full(len(p), np.nan) for k in ("DIR", "ITER", "INJ")}
    for Y in YEARS:
        jan = np.datetime64(f"{Y}-01-01")
        te = (dt >= jan) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        ok = np.isfinite(X).all(1)
        tr1 = ok & np.isfinite(y1) & (tp1 < jan)
        trh = ok & np.isfinite(yh) & (tph < jan)
        b1, a1, s1 = fit(X, np.log(y1), tk, tr1)
        bh, ah, sh = fit(X, np.log(yh), tk, trh)
        av1 = np.array([a1.get(s, np.nan) for s in tk])
        avh = np.array([ah.get(s, np.nan) for s in tk])
        dir_ = avh + X @ bh
        itr = iterate(W, b1, av1, s1, h)
        inj = iterate(W, b1, av1, s1, h, first=hh1)
        out["DIR"][te] = (dir_ + cal(yh, dir_, tk, trh))[te]
        out["ITER"][te] = (itr + cal(yh, itr, tk, trh))[te]
        trj = trh & np.isfinite(hh1)
        out["INJ"][te] = (inj + cal(yh, inj, tk, trj))[te] if trj.sum() > 2000 else out["ITER"][te]
        print(f"  h{h} {Y}: b1 {np.round(b1, 3)}, s²₁ {s1:.3f}; b{h} {np.round(bh, 3)}, s²_h {sh:.3f}")
    return out


def main(hs=(5, 22)):
    p = panel_rv()
    print("панель:", p["date"].min().date(), "…", p["date"].max().date(), len(p))
    W = windows(p)
    k1 = K.core(1)
    hh = K.hybrids(1, k1)["HH½"]
    m1 = k1[["date", "ticker"]].assign(hh=hh)
    pk = p[["date", "ticker"]].merge(m1, on=["date", "ticker"], how="left", validate="one_to_one")
    hh1 = pk["hh"].to_numpy()
    for h in hs:
        fc = forecasts(h, p, W, hh1)
        key = K.core(h)
        f = p[["date", "ticker"]].assign(**fc)
        m = key.merge(f, on=["date", "ticker"], how="left", validate="one_to_one")
        hy = K.hybrids(h, m)
        y = m["y"].to_numpy()
        ser = {"HAR-J FINAL (ядро FIX)": m["lk"].to_numpy(), "DIR": m["DIR"].to_numpy(), "ITER": m["ITER"].to_numpy(),
               "INJ (HH½ → рекурсия)": m["INJ"].to_numpy(), **hy}
        if h == 22:
            p5 = K.other_h(5, m, "hyb")
            ser["P5½ (гибрид h5 дня d)"] = p5
            ser["√(M22·INJ)"] = 0.5 * (hy["M22"] + ser["INJ (HH½ → рекурсия)"])
            ser["(M22·P5½·INJ)^⅓"] = (hy["M22"] + p5 + ser["INJ (HH½ → рекурсия)"]) / 3
            ser["√(HS22·INJ)"] = 0.5 * (hy["HS22"] + ser["INJ (HH½ → рекурсия)"])
            ser["√(ядро·INJ)"] = 0.5 * (m["lk"].to_numpy() + ser["INJ (HH½ → рекурсия)"])
            bases = ("M22", "HS22")
        else:
            ser["√(P5½·INJ)"] = 0.5 * (hy["P5½"] + ser["INJ (HH½ → рекурсия)"])
            ser["√(ядро·INJ)"] = 0.5 * (m["lk"].to_numpy() + ser["INJ (HH½ → рекурсия)"])
            bases = ("P5½", "F5c")
        ok = np.ones(len(m), bool)
        for v in ser.values():
            ok &= np.isfinite(v)
        km = m[ok].reset_index(drop=True)
        print(f"\n## h = {h}: строк ключа {len(m)}, общих {ok.sum()} (годы {sorted(km['date'].dt.year.unique())})")
        print(K.C.HEAD)
        for bn in bases:
            for nm, v in ser.items():
                if nm == bn:
                    continue
                print(K.C.fmt(K.row(km, y[ok], ser[bn][ok], v[ok], h, nm, bn)))
            print()
        print("ITER против DIR:", K.C.fmt(K.row(km, y[ok], ser["DIR"][ok], ser["ITER"][ok], h, "ITER", "DIR")))
        print("INJ против ITER:", K.C.fmt(K.row(km, y[ok], ser["ITER"][ok], ser["INJ (HH½ → рекурсия)"][ok], h, "INJ", "ITER")))
        print("ITER против ядра:", K.C.fmt(K.row(km, y[ok], ser["HAR-J FINAL (ядро FIX)"][ok], ser["ITER"][ok], h, "ITER", "ядро")))
        e = {n: float(np.mean(np.log(y[ok]) - v[ok])) for n, v in ser.items()}
        print("среднее ln(y/F):", {n: round(v, 3) for n, v in e.items()})
    print("OK e2")


if __name__ == "__main__":
    sys.exit(main(tuple(int(a) for a in sys.argv[1:]) or (5, 22)))
