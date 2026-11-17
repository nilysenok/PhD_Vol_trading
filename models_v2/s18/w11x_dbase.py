"""W11, роль M: D-base (разность эффектов способа обучения между основами, план `W11/W11_STAT_PLAN.md` разд. 4в) и различие коэффициентов W11-S1cA / W9-U1n по месяцам (разд. 4д).
Чистые функции по массивам и кадрам; ничего не пишут. D-base — диагностика, не критерий: d_t = (l_S1cA − l_U1n) − (l_S1c − l_S2n) в абсолютных единицах QLIKE; тест двусторонний (знак e_A заранее не известен).
Эталонные реализации — `sign_w11.py` статистика (G8)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w5_eval_t as T5
from models_v2.s18 import a_eval_stat as S

H, U, S1, S2 = "W11-S1cA", "W9-U1n", "W8-S1c", "W8-S2n"
EARLY, DAY, ACTIVE_FROM, TOL = 649, "2022-02-24", "2020-08-03", 1e-10
COLS = ["p1", "p2", "p3", "p4", "p5", "p6", "k"]


def two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def core(ls: dict, keep=None, lag=None, mode: str = "ok") -> dict:
    """d_t, d̄ и тест по строкам `keep`. `mode` — только мутанты самопроверки: «pct» (d̄ из разности Δ %), «one» (односторонний p)."""
    keep = np.ones(len(ls[H]), bool) if keep is None else keep
    l = {k: np.asarray(ls[k])[keep] for k in (H, U, S1, S2)}
    dt = (l[H] - l[U]) - (l[S1] - l[S2])
    lag = S.nw_lag(len(dt)) if lag is None else lag
    r = S.dm_nw(l[U] + l[S1], l[H] + l[S2], lag)
    bm = dt[S.idx_for(len(dt))].mean(axis=1)
    q = {k: float(v.mean()) for k, v in l.items()}
    dbar = float(dt.mean())
    if mode == "pct":
        dbar = 100 * (q[H] - q[U]) / q[U] - 100 * (q[S1] - q[S2]) / q[S2]
    p2 = r["p_one"] if mode == "one" else two_sided(r["stat"])
    return dict(dt=dt, dbar=dbar, z=r["stat"], mean_d=r["mean_d"], lag=lag, p_one=r["p_one"], p_two=p2, lo90=float(np.percentile(bm, 5)), hi90=float(np.percentile(bm, 95)),
                p_boot2=min(1.0, 2 * min(np.sum(bm >= 0) + 1, np.sum(bm <= 0) + 1) / (len(bm) + 1)), eA=q[H] - q[U], eS=q[S1] - q[S2], bdir=q[H] - q[S1], bdist=q[U] - q[S2],
                nzero=int(np.sum(dt == 0.0)), n=len(dt))


def dbase_rows(ls: dict, tp, d, N: int) -> tuple:
    """Одна строка W11_DBASE.csv и строки периодов для W11_YEARS.csv (split = dbase). Тождества — SystemExit при нарушении."""
    tp, n = pd.DatetimeIndex(tp), len(tp)
    r = core(ls)
    day = np.asarray(tp == pd.Timestamp(DAY))
    act = np.asarray(pd.DatetimeIndex(d) >= pd.Timestamp(ACTIVE_FROM))
    r5, rw, ra = core(ls, lag=5), core(ls, keep=~day), core(ls, keep=act)
    dt = r["dt"]
    mk = T5.masks(tp)
    per = {p: float(dt[m].sum()) / n for p, m in mk.items() if p not in (T5.H1, T5.H2)}
    hal = {p: float(dt[mk[p]].sum()) / n for p in (T5.H1, T5.H2)}
    gaps = dict(gap_eA_eS=r["dbar"] - (r["eA"] - r["eS"]), gap_dir_dist=r["dbar"] - (r["bdir"] - r["bdist"]), gap_sign=r["mean_d"] + r["dbar"], gap_periods=sum(per.values()) - r["dbar"],
                gap_halves=sum(hal.values()) - r["dbar"], gap_day=float(dt[~day].sum()) / n + float(dt[day].sum()) / n - r["dbar"])
    if r["n"] != 2198 or int(day.sum()) != 1 or max(abs(v) for v in gaps.values()) > TOL or r["nzero"] < EARLY or not np.all(dt[:EARLY] == 0.0):
        raise SystemExit("D-base: тождества, n = 2198 или d_t = 0 на 649 ранних датах нарушены — отказ")
    row = dict(n=n, e_A=r["eA"], e_S=r["eS"], b_dir=r["bdir"], b_dist=r["bdist"], dbar=r["dbar"], lo90=r["lo90"], hi90=r["hi90"], z=r["z"], lag=r["lag"], p_two=r["p_two"], p_two_lag5=r5["p_two"],
               p_one_info=r["p_one"], p_boot_two=r["p_boot2"], p_bonf_N=min(1.0, N * r["p_two"]), n_holm=N, n_zero=r["nzero"], c_day_20220224=float(dt[day].sum()) / n, dbar_wo_day=rw["dbar"],
               p_two_wo_day=rw["p_two"], n_wo_day=rw["n"], dbar_active=ra["dbar"], p_two_active=ra["p_two"], n_active=ra["n"], **gaps)
    yrs = []
    for p, m in mk.items():
        c, kind = (hal[p], "half") if p in hal else (per[p], "period")
        k = int(m.sum())
        p2 = two_sided(S.dm_nw(np.zeros(k), dt[m], S.nw_lag(k))["stat"]) if k >= 30 else np.nan
        yrs.append(dict(hypothesis="D-base", series=H, base="d_t", split="dbase", kind=kind, period=p, n=k, share_dates=float(m.mean()), contrib_abs=c, dbar_period=float(dt[m].mean()),
                        p_two=p2, sum_gap=abs(sum((hal if kind == "half" else per).values()) - r["dbar"])))
    return row, yrs


def months_of(df: pd.DataFrame, d) -> pd.DataFrame:
    """Значения по активному месяцу (календарный месяц d); внутри месяца постоянны — иначе отказ."""
    g = df.assign(m=pd.DatetimeIndex(d).strftime("%Y-%m"))
    g = g[np.isfinite(g["p1"].to_numpy(float))]
    if (g.groupby("m")[COLS + ["p0"]].nunique() > 1).any().any():
        raise SystemExit("коэффициенты не постоянны внутри месяца — отказ записи")
    return g.groupby("m", sort=True)[COLS + ["p0"]].first()


def coef_summary(mh: pd.DataFrame, mb: pd.DataFrame, cols=COLS) -> pd.DataFrame:
    """Сводка по месяцам (не по строкам дат): среднее, sd (ddof 1), min, max, разности, корреляция Пирсона, доля одинаковых знаков."""
    if list(mh.index) != list(mb.index):
        raise SystemExit("месяцы рядов различаются — отказ записи")
    rows = []
    for c in cols:
        a, b = mh[c].to_numpy(float), mb[c].to_numpy(float)
        dd = a - b
        rows.append(dict(split="summary", coef=c, mean_h=a.mean(), sd_h=a.std(ddof=1), min_h=a.min(), max_h=a.max(), mean_b=b.mean(), sd_b=b.std(ddof=1), min_b=b.min(), max_b=b.max(),
                         mean_diff=dd.mean(), sd_diff=dd.std(ddof=1), max_abs_diff=np.abs(dd).max(), corr=float(np.corrcoef(a, b)[0, 1]), same_sign=float(np.mean(np.sign(a) == np.sign(b))), months=len(a)))
    return pd.DataFrame(rows)


def coef_table(fh: pd.DataFrame, fb: pd.DataFrame, f1: pd.DataFrame, d) -> pd.DataFrame:
    """W11_COEF.csv: month (значения и разности p1…p6, k; p0 — без разностей), summary, fit (старт, разброс, градиент S1cA). Тождество месяца включения: S1cA = W8-S1c побитно."""
    mh, mb, m1 = months_of(fh, d), months_of(fb, d), months_of(f1, d)
    if not np.all(mh["p0"].to_numpy() == 0.0):
        raise SystemExit("p0 W11-S1cA ≠ 0 — отказ записи")
    first = mh.index[0]
    if first != "2020-08" or mh.loc[first, COLS].to_numpy(float).tobytes() != m1.loc[first, COLS].to_numpy(float).tobytes():
        raise SystemExit("месяц включения 2020-08: W11-S1cA ≠ W8-S1c побитно — отказ записи")
    out = pd.DataFrame({"split": "month", "month": mh.index})
    for c in COLS:
        out[c + "_h"], out[c + "_b"], out[c + "_diff"] = mh[c].to_numpy(float), mb[c].to_numpy(float), mh[c].to_numpy(float) - mb[c].to_numpy(float)
    out["p0_h"], out["p0_b"] = mh["p0"].to_numpy(float), mb["p0"].to_numpy(float)
    act = fh[np.isfinite(fh["p1"].to_numpy(float))]
    st = act.assign(m=pd.DatetimeIndex(np.asarray(d)[act.index]).strftime("%Y-%m")).groupby("m")["fit_start"].first()
    fit = [dict(split="fit", coef="fit_start=%g" % v, months=int(c)) for v, c in st.value_counts().sort_index().items()]
    fit += [dict(split="fit", coef="max_fit_spread", mean_h=float(act["fit_spread"].max())), dict(split="fit", coef="max_fit_grad", mean_h=float(act["fit_grad"].max()))]
    return pd.concat([out, coef_summary(mh, mb), pd.DataFrame(fit)], ignore_index=True)
