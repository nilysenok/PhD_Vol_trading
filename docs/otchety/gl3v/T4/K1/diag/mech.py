"""Р8-K1, механизм и потолок K1 на dev (t⁺ ≤ 2021-12-31) по сохранённым рядам: HAR-J, XGBoost, LightGBM (версии exact FIX),
HAR-C h5, гибрид манифеста и его B0. Диагностика, не регистрация: в реестр и ряды ничего не пишется; full не читается.

  python3 -W ignore docs/otchety/gl3v/T4/K1/diag/mech.py [--write] [--nperm N]

Варианты поправки на строках t⁺ = дата гэпа (событие свода Д8, announce_pit ≤ d):
  K1     F = F⁰ + g², g = ln(1 − ΣDPS/P_d) — определение `t4c5.events` без изменений (VTBR: DPS в единицах до консолидации);
  K1v    то же, DPS VTBR с реестром < 2024-07-15 × 5000 (цены баров ретроспективно приведены поставщиком, `data/corporate_actions.csv`);
  K1c    F⁰ + c·g² (K1v), c — лучший на dev из сетки (просмотр: форма-потолок, не ступень);
  ORon   F⁰ + r_on² — реализованный ночной разрыв дня t⁺ (оракул «знаю величину гэпа», будущее);
  ORy    потеря строки гэпа = 0 (верхняя граница любой поправки дня гэпа);
  K1p    плацебо: g² на дате + 10 сессий; K1m1/K1p1 — дата гэпа −1/+1 сессия (№ 34);
  к2     событие в случайный день того же года той же бумаги (seed 1…N, `events.permute_in_year`); кT — бумаги событий
         переставлены внутри года (доходность DPS/P события переносится на другую бумагу).
Все потери — среднее по зёрнам ряда (№ 221). М17 — среднее по 17 бумагам среднего потерь бумаги (`t4c2.rule`).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

import k1lib as K
from models_v2.gl3v.common import evalq, stats as ST
from models_v2.gl3v.t4c5 import events as EV

VTBR_CONS, VTBR_K = pd.Timestamp("2024-07-15"), 5000.0
C_GRID = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def vtbr_fix(ev: pd.DataFrame) -> pd.DataFrame:
    m = (ev["ticker"] == "VTBR") & (ev["record_date"] < VTBR_CONS)
    return ev.assign(dps=np.where(m, ev["dps"] * VTBR_K, ev["dps"]))


def shift_gap(ev: pd.DataFrame, cal: np.ndarray, k: int) -> pd.DataFrame:
    j = np.searchsorted(cal, ev["gap"].to_numpy("datetime64[ns]")) + k
    ok = (j >= 0) & (j < len(cal))
    return ev[ok].assign(gap=pd.DatetimeIndex(cal[j[ok]])).reset_index(drop=True)


def ann_buffer(ev: pd.DataFrame, cal: np.ndarray, k: int) -> pd.DataFrame:
    """Запас PIT: дата объявления сдвинута на k сессий позже (событие известно только с announce_pit + k сессий)."""
    j = np.searchsorted(cal, ev["announce_pit"].to_numpy("datetime64[ns]")) + k
    ok = j < len(cal)
    return ev[ok].assign(announce_pit=pd.DatetimeIndex(cal[j[ok]])).reset_index(drop=True)


def permute_tickers(ev: pd.DataFrame, close: pd.DataFrame, cal: np.ndarray, seed: int) -> pd.DataFrame:
    """Внутри года гэпа бумаги событий переставлены; DPS пересчитан, чтобы доходность DPS/P(гэп − 1) события сохранилась."""
    rng = np.random.default_rng(seed)
    cl = close.set_index(["ticker", "date"])["close"]
    prev = pd.DatetimeIndex(cal[np.searchsorted(cal, ev["gap"].to_numpy("datetime64[ns]")) - 1])
    q = np.array([r.dps / cl.get((r.ticker, p), np.nan) for r, p in zip(ev.itertuples(index=False), prev)])
    out = ev.assign(q=q, prev=prev).copy()
    for y, idx in out.groupby(out["gap"].dt.year).groups.items():
        idx = np.asarray(idx)
        out.loc[idx, "ticker"] = out.loc[idx, "ticker"].to_numpy()[rng.permutation(len(idx))]
    out["dps"] = [r.q * cl.get((r.ticker, r.prev), np.nan) for r in out.itertuples(index=False)]
    return out[np.isfinite(out["dps"])][ev.columns].reset_index(drop=True)


def p_card(x: np.ndarray, h: int) -> float:
    """STAT_CARD: HLN, Бартлетт, лаг h − 1 + ⌈4(T/100)^{2/9}⌉, t(T − 1), односторонний (alt лучше)."""
    T = len(x)
    lag = h - 1 + int(np.ceil(4 * (T / 100.0) ** (2.0 / 9.0)))
    t = x.mean() / np.sqrt(ST._lrv(x, lag) / T)
    t *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(sps.t.sf(t, T - 1))


def cmp(fr: pd.DataFrame, lb: np.ndarray, la: np.ndarray, h: int) -> dict:
    L = fr[["date", "ticker"]].assign(B=lb, X=la)
    mb, ma = K.m17_of(fr, lb), K.m17_of(fr, la)
    yr = fr["date"].dt.year.to_numpy()
    yb = {y: K.m17_of(fr[yr == y], lb[yr == y]) for y in range(2017, 2022)}
    ya = {y: K.m17_of(fr[yr == y], la[yr == y]) for y in range(2017, 2022)}
    tb = pd.Series(lb).groupby(fr["ticker"].to_numpy()).mean()
    ta = pd.Series(la).groupby(fr["ticker"].to_numpy()).mean()
    x = ST.daily_diff(L, "B", "X").to_numpy()
    return dict(m17_base=mb, m17=ma, adv_pct=100 * (1 - ma / mb), p_nw=ST.t_nw(x, ST.lag_for(h))["p1"], p_card=p_card(x, h),
                years_better=int(sum(ya[y] < yb[y] for y in yb)), worst_year_pct=100 * max(ya[y] / yb[y] - 1 for y in yb),
                tick_better=int((ta < tb).sum()), years_adv_pct={y: round(100 * (1 - ya[y] / yb[y]), 3) for y in yb})


def series_losses(frames: list) -> tuple:
    """Общие ключи зёрен; F по зёрнам (матрица) и кадр ключей."""
    base = frames[0][["date", "ticker", "tp", "rv"]]
    F = []
    for f in frames:
        m = base.merge(f[["date", "ticker", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")
        if m["f"].isna().any():
            raise RuntimeError("ключи зёрен различаются")
        F.append(m["f"].to_numpy(float))
    keep = base["rv"].to_numpy(float) > 0
    return base[keep].reset_index(drop=True), np.vstack(F)[:, keep]


def loss(fr: pd.DataFrame, F: np.ndarray, add: np.ndarray | None = None) -> np.ndarray:
    a = 0.0 if add is None else add
    return np.mean([evalq.qlike(fr["rv"].to_numpy(float), f + a) for f in F], axis=0)


def run(nperm: int) -> dict:
    ev0 = K.events_dev()
    evv = vtbr_fix(ev0)
    cal, cal_t, close = K.calendar(), K.cal_by_ticker(), K.closes()
    on = K.overnight().set_index(["ticker", "date"])["r_on"]
    res, gaprows, post, perm = [], [], [], []
    for h in K.HS:
        for name, frames in K.all_series(h).items():
            fr, F = series_losses(frames)
            fr = fr.assign(date=pd.to_datetime(fr["date"]), tp=pd.to_datetime(fr["tp"]))
            g2 = EV.g2_rows(fr, ev0, close)
            g2v = EV.g2_rows(fr, evv, close)
            # строки t⁺ = гэп без условия PIT (для счёта; поправка — только PIT)
            m_all = fr[["ticker", "tp"]].merge(evv[["ticker", "gap"]].drop_duplicates(), left_on=["ticker", "tp"], right_on=["ticker", "gap"], how="left")["gap"].notna().to_numpy()
            gap = g2v > 0
            lb = loss(fr, F)
            onr = np.array([on.get((t, d), np.nan) for t, d in zip(fr["ticker"], fr["tp"])])
            on2 = np.where(gap & np.isfinite(onr), onr ** 2, 0.0)
            V = {"K1": loss(fr, F, g2), "K1v": loss(fr, F, g2v), "ORon": loss(fr, F, on2), "ORy": np.where(gap, 0.0, lb),
                 "K1p": loss(fr, F, EV.g2_rows(fr, EV.shift_sessions(evv, cal_t, EV.SHIFT_P), close)),
                 "K1m1": loss(fr, F, EV.g2_rows(fr, shift_gap(evv, cal, -1), close)),
                 "K1p1": loss(fr, F, EV.g2_rows(fr, shift_gap(evv, cal, +1), close)),
                 "K1b10": loss(fr, F, EV.g2_rows(fr, ann_buffer(evv, cal, 10), close))}
            cs = {c: K.m17_of(fr, loss(fr, F, c * g2v)) for c in C_GRID}
            cbest = min(cs, key=cs.get)
            V[f"K1c"] = loss(fr, F, cbest * g2v)
            for v, la in V.items():
                res.append(dict(h=h, series=name, variant=v, **cmp(fr, lb, la, h), **({"c": cbest} if v == "K1c" else {})))
            # к2 и кT
            m_k1 = K.m17_of(fr, V["K1v"])
            pk2 = [K.m17_of(fr, loss(fr, F, EV.g2_rows(fr, EV.permute_in_year(evv, cal_t, s), close))) for s in range(1, nperm + 1)]
            pkt = [K.m17_of(fr, loss(fr, F, EV.g2_rows(fr, permute_tickers(evv, close, cal, s), close))) for s in range(1, nperm + 1)]
            perm.append(dict(h=h, series=name, m17_K1v=m_k1, m17_base=K.m17_of(fr, lb), k2_min=min(pk2), k2_med=float(np.median(pk2)),
                             p_k2=(1 + sum(x <= m_k1 for x in pk2)) / (nperm + 1), kT_min=min(pkt), kT_med=float(np.median(pkt)),
                             p_kT=(1 + sum(x <= m_k1 for x in pkt)) / (nperm + 1)))
            # строки гэпа
            Fm = F.mean(axis=0)
            r = fr["rv"].to_numpy(float) / Fm
            mb = K.m17_of(fr, lb)
            gaprows.append(dict(h=h, series=name, n_rows=int(len(fr)), n_gap_all=int(m_all.sum()), n_gap_pit_K1v=int(gap.sum()),
                                n_gap_pit_K1=int((g2 > 0).sum()), n_window=int(window_rows(fr, evv, h)),
                                share_m17_pct=100 * K.m17_of(fr, lb, gap) / mb, mean_y_over_F=float(r[gap].mean()), med_y_over_F=float(np.median(r[gap])),
                                mean_g2_over_F=float((g2v / Fm)[gap].mean()), med_on2_over_g2=float(np.median(on2[gap] / g2v[gap])),
                                med_on2_over_y=float(np.median(on2[gap] / fr["rv"].to_numpy(float)[gap])),
                                q_gap_base=float(lb[gap].mean()), q_gap_K1v=float(V["K1v"][gap].mean()), q_gap_ORon=float(V["ORon"][gap].mean()),
                                q_other_base=float(lb[~gap].mean()), over_K1v=float(((Fm + g2v) > fr["rv"].to_numpy(float))[gap].mean())))
            post.append(dict(h=h, series=name, **post_gap(fr, evv, cal, lb, Fm)))
            print(h, name, f"base {mb:.4f}", {k: round(100 * (1 - K.m17_of(fr, x) / mb), 2) for k, x in V.items()}, f"c*={cbest}", flush=True)
    return dict(res=res, gaprows=gaprows, post=post, perm=perm)


def window_rows(fr: pd.DataFrame, ev: pd.DataFrame, h: int) -> int:
    """Строки, у которых дата гэпа той же бумаги в [d + 1, t⁺] (окно шкалы С); для шкалы О важна только t⁺."""
    n = 0
    for t, g in fr.groupby("ticker"):
        gaps = np.sort(ev.loc[ev["ticker"] == t, "gap"].to_numpy("datetime64[ns]"))
        d, tp = g["date"].to_numpy("datetime64[ns]"), g["tp"].to_numpy("datetime64[ns]")
        n += int((np.searchsorted(gaps, tp, side="right") - np.searchsorted(gaps, d, side="right") > 0).sum())
    return n


def post_gap(fr: pd.DataFrame, ev: pd.DataFrame, cal: np.ndarray, lb: np.ndarray, Fm: np.ndarray) -> dict:
    """Строки, где гэп уже во входах дня d (d − гэп = 0…4 и 5…21 сессий): смещение ln(F/y) и потеря против прочих строк."""
    pos = {d: i for i, d in enumerate(pd.DatetimeIndex(cal))}
    k = np.full(len(fr), 10 ** 6)
    for t, g in fr.groupby("ticker"):
        gi = sorted(pos[x] for x in ev.loc[ev["ticker"] == t, "gap"] if x in pos)
        if not gi:
            continue
        di = np.array([pos[x] for x in g["date"]])
        j = np.searchsorted(gi, di, side="right") - 1
        k[g.index.to_numpy()] = np.where(j >= 0, di - np.array(gi)[np.maximum(j, 0)], 10 ** 6)
    e = np.log(Fm / fr["rv"].to_numpy(float))
    out = {}
    for lab, m in (("k0_4", (k >= 0) & (k <= 4)), ("k5_21", (k >= 5) & (k <= 21)), ("other", k > 21)):
        out[f"n_{lab}"], out[f"bias_{lab}"], out[f"q_{lab}"] = int(m.sum()), float(e[m].mean()), float(lb[m].mean())
    out["excess_m17_pct_k0_21"] = 100 * K.m17_of(fr, lb - out["q_other"], (k >= 0) & (k <= 21)) / K.m17_of(fr, lb)
    return out


def main(a: list) -> None:
    nperm = 19
    if "--nperm" in a:
        nperm = int(a[a.index("--nperm") + 1])
        a = [x for i, x in enumerate(a) if x != "--nperm" and (i == 0 or a[i - 1] != "--nperm")]
    if any(x != "--write" for x in a):
        raise SystemExit(__doc__)
    r = run(nperm)
    for k in ("gaprows", "post", "perm"):
        print(pd.DataFrame(r[k]).to_string())
    if a:
        pd.DataFrame(r["res"]).to_csv(K.OUT / "MECH.csv", index=False, float_format="%.6g")
        pd.DataFrame(r["gaprows"]).to_csv(K.OUT / "MECH_GAPROWS.csv", index=False, float_format="%.6g")
        pd.DataFrame(r["post"]).to_csv(K.OUT / "MECH_POST.csv", index=False, float_format="%.6g")
        pd.DataFrame(r["perm"]).to_csv(K.OUT / "MECH_PERM.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main(sys.argv[1:])
