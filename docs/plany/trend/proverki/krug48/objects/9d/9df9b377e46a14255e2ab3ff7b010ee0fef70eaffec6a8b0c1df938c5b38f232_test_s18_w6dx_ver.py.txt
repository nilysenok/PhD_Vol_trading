"""W6_DX (Ж-283, 5а): независимый пересчёт таблиц диагностики Q1/Q2/Q2L — свои формулы (`test_s18_wp_eval`: QLIKE, DM NW-8, бутстрап), не `a_eval_*` / `w6dx*`; сверка с `FULL_TABLE`, `DAY_0224`, `EVAL_YEARS` на реальных таблицах.
Реальные выходы `docs/otchety/harj_struct/W6_DX/` только читаются; `--write` / `--check` и мутанты — на копиях в tmp_path (`test_s18_w6dx_mut.py`, `…_syn.py`, `…_doc.py`). Ловятся только AssertionError / SystemExit."""
from __future__ import annotations

import functools
import json
import math

import numpy as np
import pandas as pd

import test_s18_wp_eval as T
import test_s18_wq_eval as E
from models_v2.s18 import wf_data as WFD

ROOT, DXD, Q2L = E.ROOT, E.ROOT / "docs/otchety/harj_struct/W6_DX", E.ROOT / "data/regen/harj_struct/W7/R/W7-Q2L.parquet"
ACTIVE, ARCH_END, QS, KS = pd.Timestamp("2020-08-03"), pd.Timestamp("2026-02-27"), (1, 5, 25, 50, 75, 95, 99), (1, 5, 22)
HR1 = ("W6-Q2", "W7-Q2L")


@functools.lru_cache(None)
def own():
    y, tp, F = E.inputs()
    F = dict(F, **{"W7-Q2L": pd.read_parquet(Q2L)["F"].to_numpy(float)})
    return y, pd.DatetimeIndex(tp), pd.DatetimeIndex(pd.read_parquet(WFD.RCK)["d"]), {k: T.ql(y, v) for k, v in F.items()}


def key_n(k: str) -> int:
    return json.loads(T.CKPT.read_text(encoding="utf-8"))[k]["n"]


def lag(n: int) -> int:
    return math.ceil(4.0 * (n / 100.0) ** (2.0 / 9.0))


def p_dm(lb, lh) -> float:
    d = lb - lh
    v = T.nw_var(d, lag(len(d)))
    return float("nan") if not v > 0 else 0.5 * math.erfc(d.mean() / math.sqrt(v) / math.sqrt(2))


def csvx(name: str) -> pd.DataFrame:
    df = pd.read_csv(DXD / (name + ".csv"), comment="#", dtype={"period": str})
    for c in ("family_hyp", "verdict", "adj"):
        if c in df:
            df[c] = df[c].fillna("")
    return df


def close(a, b, tol=1e-9) -> bool:
    a, b = float(a), float(b)
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol * (1.0 + abs(b))


def cmp_table(df, boot=False) -> list:
    y, tp, d, ls = own()
    fam = pd.read_csv(E.QD / "EVAL_STATS.csv", comment="#")
    fam = fam[(fam["kind"] == "main") & (fam["window"] == "M")]
    N6, N7, bad = key_n("S.W6.Q.registered"), key_n("S.W7.R.registered"), []
    for r in df.itertuples():
        h, b = r.series, r.base
        lh, lb, tag, p = ls[h], ls[b], "%s|%s" % (r.series, r.base), p_dm(ls[b], ls[h])
        for ok, what in ((close(lh.mean(), r.qlike_h) and close(lb.mean(), r.qlike_b), "QLIKE"), (abs(100 * (lh.mean() - lb.mean()) / lb.mean() - r.delta_pct) < 1e-7, "Δ"), (abs(p - r.p_dm) < 1e-6, "p DM")):
            bad += [] if ok else [tag + ": " + what]
        if boot:
            bd = 100 * (lh[T.boot_idx(len(y))].mean(1) - lb[T.boot_idx(len(y))].mean(1)) / lb.mean()
            lo, hi = np.percentile(bd, [5, 95])
            tol = 0.04 * (r.hi90 - r.lo90)
            bad += [] if abs(lo - r.lo90) <= tol and abs(hi - r.hi90) <= tol and abs((bd >= 0).mean() - r.p_boot) <= 0.02 else [tag + ": бутстрап"]
        f = fam[(fam["series"] == h) & (fam["base"] == b)]
        if (h, b) == HR1:
            ok = abs(r.p_adj - min(1.0, N7 * p)) < 1e-9 and r.adj.startswith("Холм N %d" % N7) and r.family_hyp == "H-R1"
        elif r.family_hyp:
            ok = len(f) == 1 and f.iloc[0]["hypothesis"] == r.family_hyp and abs(f.iloc[0]["p_holm_N"] - r.p_adj) < 1e-9 and r.adj.startswith("Холм N %d" % N6)
        else:
            N = N7 if "W7-Q2L" in (h, b) else N6
            ok = f.empty and abs(min(1.0, N * p) - r.p_adj) < 1e-9 and ("Бонферрони" in r.adj) and str(N) in r.adj
        bad += [] if ok else [tag + ": p скорр. / вид / N"]
        if (h, b) == HR1:
            conf = r.delta_pct < 0 and r.p_adj < 0.05 and r.p_spa_c < 0.05
            bad += [] if r.verdict.startswith("Q2 лучше Q2L; подтверждено" if conf else ("Q2 численно лучше Q2L; не подтверждено" if r.delta_pct < 0 else "Q2 численно не лучше Q2L")) else [tag + ": вердикт"]
        else:
            bad += [] if (r.verdict == "" and np.isnan(r.p_spa_c)) else [tag + ": вердикт / SPA вне H-R1"]
    return bad


def cmp_day(df) -> list:
    y, tp, d, ls = own()
    i, n, bad = int(np.flatnonzero(tp.to_numpy("datetime64[D]") == np.datetime64("2022-02-24"))[0]), len(tp), []
    m = np.ones(n, bool)
    m[i] = False
    for r in df.itertuples():
        lh, lb = ls[r.series], ls[r.base]
        qb = lb.mean()
        c, full = 100.0 * (lh[i] - lb[i]) / n / qb, 100.0 * (lh.mean() - qb) / qb
        exp = dict(delta_full_pct=full, day_contrib_pp=c, day_share=c / full, delta_minus_c_pct=full - c, delta_wo_pct=100.0 * (lh[m].mean() - lb[m].mean()) / lb[m].mean())
        ok = r.n_wo == n - 1 and all(close(getattr(r, k), v, 1e-9) for k, v in exp.items()) and close(r.p_dm_wo, p_dm(lb[m], lh[m]), 1e-6)
        bad += [] if ok else ["%s|%s: день" % (r.series, r.base)]
    return bad


def cmp_dist(df) -> list:
    y, tp, d, ls = own()
    yr, bad = tp.year.to_numpy(), []
    masks = {"all": np.ones(len(tp), bool), "active": np.asarray(d >= ACTIVE), **{"year:%d" % k: yr == k for k in np.unique(yr)}}
    for r in df.itertuples():
        m = masks[r.scope]
        dd, qb = (ls[r.series] - ls[r.base])[m], ls[r.base][m].mean()
        w, lo, nn, s = dd < 0, dd > 0, int((dd < 0).sum() + (dd > 0).sum()), np.sort(dd)
        exp = dict(share_win=w.sum() / nn, share_loss=lo.sum() / nn, mean_win_pct=100 * dd[w].mean() / qb if w.any() else np.nan, mean_loss_pct=100 * dd[lo].mean() / qb if lo.any() else np.nan,
                   sum_win_pp=100 * dd[w].sum() / (len(dd) * qb), sum_loss_pp=100 * dd[lo].sum() / (len(dd) * qb), delta_pct=100 * dd.mean() / qb,
                   **{"q%02d" % q: np.percentile(dd, q) for q in QS}, **{"best%d_pp" % k: 100 * s[:k].sum() / (len(dd) * qb) for k in KS}, **{"worst%d_pp" % k: 100 * s[-k:].sum() / (len(dd) * qb) for k in KS})
        ok = (r.n, r.wins, r.losses, r.ties) == (len(dd), int(w.sum()), int(lo.sum()), int((dd == 0).sum())) and all(close(getattr(r, k), v) for k, v in exp.items())
        bad += [] if ok else ["%s|%s|%s: распределение" % (r.series, r.base, r.scope)]
    return bad


def period_masks(tp) -> dict:
    y = tp.year.to_numpy()
    return {**{str(k): y == k for k in range(2018, 2026)}, "2026_до_27.02": (y == 2026) & (tp <= ARCH_END), "2026_F": tp > ARCH_END, "h1_2018-2021": y <= 2021, "h2_2022-2026": y >= 2022}


def cmp_years(df) -> list:
    y, tp, d, ls = own()
    mk, n, bad = period_masks(tp), len(tp), []
    for (h, b), g in df.groupby(["series", "base"], sort=False):
        lh, lb = ls[h], ls[b]
        full, qb = 100.0 * (lh.mean() - lb.mean()) / lb.mean(), lb.mean()
        for r in g.itertuples():
            m = mk[r.period]
            c = 100.0 * (lh[m] - lb[m]).sum() / (n * qb)
            ok = r.n == m.sum() and close(r.q_series, lh[m].mean()) and close(r.q_base, lb[m].mean()) and close(r.contrib_pp, c) and close(r.delta_total_pct, full) and close(r.delta_pct, 100.0 * (lh[m].mean() / lb[m].mean() - 1.0))
            ok = ok and close(r.p_dm_period, p_dm(lb[m], lh[m]), 1e-6)
            bad += [] if ok else ["%s|%s|%s: период" % (h, b, r.period)]
        for kind in ("period", "half"):
            bad += [] if abs(g[g["kind"] == kind]["contrib_pp"].sum() - full) < 1e-10 else ["%s|%s: Σ вкладов (%s) ≠ Δ" % (h, b, kind)]
    return bad


def cmp_files(df, name: str, keys: list, tol_cols: list, exact_cols: list = (), rename: dict = None) -> list:
    ref = pd.read_csv(E.QD / (name + ".csv"), comment="#", dtype={"period": str}, keep_default_na=False)
    got, bad = df.rename(columns=rename or {}), []
    for _, r in ref.iterrows():
        f = got
        for k in keys:
            f = f[f[k] == r[k]]
        if f.empty:
            continue
        bad += [(name, tuple(r[k] for k in keys), c) for c in tol_cols if not close(f.iloc[0][c], r[c], 1e-9) and r[c] != ""]
        bad += [(name, tuple(r[k] for k in keys), c) for c in exact_cols if not close(f.iloc[0][c], r[c], 1e-12) and r[c] != ""]
    return bad
