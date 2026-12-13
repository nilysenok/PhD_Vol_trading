"""W9-DX (Ж-289 п. 3), тестировщик DX-T: известный ответ на синтетике для `w9dx_tab` — свои формулы (QLIKE, NW, вклады), не код проекта.
Функции `chk_*(tb, L)` принимают модуль `tb` (боевой или мутант из `test_s18_w9dx_mut.py`) и роняют AssertionError / SystemExit. Данные — синтетические, в сеть и к реальным рядам не ходим."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import w9dx_tab as TB

N, ARCH, DAY = 2198, pd.Timestamp("2026-02-27"), pd.Timestamp("2022-02-24")
U, U1, S2, RCK = TB.U, TB.U1, TB.S2, TB.RCK


def own_lag(n: int) -> int:
    return int(math.ceil(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def own_p(lb, lh, lag: int) -> float:
    """Односторонний DM (NW, Бартлетт), p малое = h лучше b."""
    d = np.asarray(lb, float) - np.asarray(lh, float)
    n, u = len(d), d - d.mean()
    lrv = float(u @ u) / n + 2 * sum((1 - k / (lag + 1)) * float(u[k:] @ u[:-k]) / n for k in range(1, lag + 1))
    return 0.5 * math.erfc(d.mean() / math.sqrt(lrv / n) / math.sqrt(2))


def own_ql(rv, F):
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def own_se(r, sel, lag: int) -> float:
    """SE среднего по группе: NW (Бартлетт) для g_t = 1[sel](r_t − r̄_sel), поэлементные суммы (без matmul), деление на n_g."""
    sel, r = np.asarray(sel, bool), np.asarray(r, float)
    g = np.where(sel, np.nan_to_num(r) - r[sel].mean(), 0.0)
    v = float(np.sum(g * g)) + 2 * sum((1 - k / (lag + 1)) * float(np.sum(g[k:] * g[:-k])) for k in range(1, lag + 1))
    return math.sqrt(max(v, 0.0)) / int(sel.sum())


def own_pit(x, k: int, minh: int) -> np.ndarray:
    x, g = np.asarray(x, float), np.zeros(len(x), int)
    for t in range(len(x)):
        h = x[: t + 1][np.isfinite(x[: t + 1])]
        if np.isfinite(x[t]) and len(h) >= minh:
            g[t] = 1 + sum(x[t] > np.quantile(h, j / k) for j in range(1, k))
    return g


def make_L(seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    tp = pd.bdate_range("2018-01-04", periods=N)
    d = tp.shift(-1)
    rv = np.exp(rng.normal(0, 0.5, N))
    sg = {U1: 0.2, S2: 0.25, RCK: 0.4, "K2": 0.5, "K3": 0.6}
    F = {k: rv * np.exp(s * rng.normal(size=N)) for k, s in sg.items()}
    act = np.arange(N) >= 600
    mi = pd.factorize(d.to_period("M").astype(str))[0]
    dlt = np.where(act, rng.normal(0, 0.04, mi.max() + 1)[mi], 0.0)
    F[U] = F[U1] * np.exp(dlt)
    un = pd.DataFrame({"k": np.where(act, dlt + 0.2, 0.0), "k_U": np.where(act, 0.2, 0.0)})
    hf = act & (rng.random(N) < 0.2)
    return dict(tp=tp.to_numpy("datetime64[ns]"), d=d.to_numpy("datetime64[ns]"), rv=rv, F=F, FA=np.exp(0.3 * np.sin(np.arange(N) / 50.0) + rng.normal(0, 0.05, N)), un=un, act=act,
                ls=AT.losses(rv, F), hflag=hf, nz=np.where(act, rng.integers(0, 3, N), 0), z=rng.normal(size=(N, 3)), hc=rng.normal(0, 0.3, N), dlt=dlt, mi=mi)


def delta(lh, lb) -> float:
    return 100.0 * (lh.mean() - lb.mean()) / lb.mean()


def close(a, b, tol=1e-10) -> bool:
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def chk_years(tb, L) -> None:
    tp, ls = pd.DatetimeIndex(L["tp"]), L["ls"]
    y, yr, n = tb.years(tp, ls), pd.DatetimeIndex(L["tp"]).year, N
    for b in tb.BASES:
        lh, lb, s = ls[U], ls[b], y[y["base"] == b]
        for kind in ("period", "half"):
            assert close(s[s["kind"] == kind]["contrib_pp"].sum(), delta(lh, lb)), "Σ c_y ≠ Δ (%s, %s)" % (b, kind)
        masks = {str(k): yr == k for k in range(2018, 2026)} | {"2026_до_27.02": (yr == 2026) & (tp <= ARCH), "2026_F": tp > ARCH}
        for p, m in masks.items():
            r = s[(s["kind"] == "period") & (s["period"] == p)].iloc[0]
            assert close(r["contrib_pp"], 100.0 * (lh[m] - lb[m]).sum() / (n * lb.mean())), "вклад %s ≠ независимому (%s)" % (p, b)
            assert close(r["delta_pct"], 100.0 * (lh[m].mean() / lb[m].mean() - 1)) and close(r["delta_abs"], lh[m].mean() - lb[m].mean()), "Δ периода %s (знак)" % p
            if b in (RCK, "K2", "K3"):
                assert r["p_dm_period"] == pytest.approx(own_p(lb[m], lh[m], own_lag(int(m.sum()))), rel=1e-9), "p DM периода %s: направление «U1n лучше»" % p
        m, r = yr == 2026, s[s["kind"] == "year_2026"].iloc[0]
        assert close(r["contrib_pp"], 100.0 * (lh[m] - lb[m]).sum() / (n * lb.mean())) and r["n"] == m.sum() and close(r["delta_total_pct"], delta(lh, lb)), "строка года 2026"
        if b in (RCK, "K2", "K3"):
            assert r["p_dm_period"] == pytest.approx(own_p(lb[m], lh[m], own_lag(int(m.sum()))), rel=1e-9) and r["p_dm_period"] < 0.5, "p DM года 2026: направление «U1n лучше»"


def chk_ttable(tb, L) -> None:
    tp, ls = pd.DatetimeIndex(L["tp"]), L["ls"]
    t, day = tb.t_table(ls, tp), np.asarray(tp == DAY)
    assert day.sum() == 1 and list(t["base"]) == list(tb.BASES)
    for _, r in t.iterrows():
        lh, lb, w = ls[U], ls[r["base"]], ~day
        assert close(r["qlike_h"], lh.mean()) and close(r["qlike_b"], lb.mean()) and close(r["delta_abs"], lh.mean() - lb.mean()), "абсолютные потери"
        assert close(r["delta_pct"], delta(lh, lb)) and np.sign(r["delta_pct"]) == np.sign(r["delta_abs"]), "знак Δ"
        assert close(r["day_pp"], 100.0 * (lh - lb)[day].sum() / N / lb.mean()), "вклад дня"
        assert r["n"] == N and r["n_wo"] == N - 1 and r["lag_wo"] == own_lag(N - 1) and close(r["delta_wo_pct"], delta(lh[w], lb[w])), "без дня"
        assert r["p_dm"] == pytest.approx(own_p(lb, lh, own_lag(N)), rel=1e-9) and r["p_dm_wo"] == pytest.approx(own_p(lb[w], lh[w], own_lag(N - 1)), rel=1e-9), "p DM"
        assert close(r["win_share"], np.mean(lh < lb))
        if r["base"] in (RCK, "K2", "K3"):
            assert r["delta_pct"] < 0 and r["p_dm"] < 0.05 and r["p_dm_wo"] < 0.05, "h лучше b: Δ < 0, p мало"
    ls2 = dict(ls, **{U: ls[RCK], RCK: ls[U]})
    r2, r1 = tb.t_table(ls2, tp).set_index("base").loc[RCK], t.set_index("base").loc[RCK]
    assert r2["delta_pct"] > 0 and r2["p_dm"] > 0.95 and r2["p_dm_wo"] > 0.95, "обратная строка: p «h лучше b» должен быть ≈ 1"


def chk_nw(tb, L=None) -> None:
    rng = np.random.default_rng(3)
    r = rng.normal(size=400)
    sel = np.zeros(400, bool)
    sel[100:300] = True
    g = r[sel] - r[sel].mean()
    assert tb.nw_se(r, sel, 0) == pytest.approx(math.sqrt(g @ g) / 200, rel=1e-12), "NW лаг 0 = sd/√n"
    ar = np.cumsum(rng.normal(size=400)) * 0.3
    assert tb.nw_se(ar, sel, 8) > 1.5 * tb.nw_se(ar, sel, 0), "лаги должны увеличивать SE при автокорреляции"
    assert math.isnan(tb.nw_se(r, np.eye(1, 400, 5, dtype=bool)[0], 3))


def chk_pit(tb, L=None) -> None:
    x = np.arange(100, dtype=float)
    g = tb.pit_group(x)
    assert (g[:59] == 0).all() and (g[59:] == 3).all(), "растущий ряд: история < 60 — группа 0, далее верхний терциль"
    assert (tb.pit_group(-x)[59:] == 1).all() and tb.pit_group(np.where(x == 70, np.nan, x))[70] == 0
    rng = np.random.default_rng(5)
    v = np.cumsum(rng.normal(size=300))
    assert np.array_equal(tb.pit_group(v), own_pit(v, 3, 60)) and np.array_equal(tb.pit_group(v, 10, 12), own_pit(v, 10, 12))
    v2, c = v.copy(), 150
    v2[c:] = v2[c:] * 5 + 3
    assert np.array_equal(tb.pit_group(v)[:c], tb.pit_group(v2)[:c]), "PIT-порог зависит от будущего (порча дат ≥ c меняет группы до c)"
    assert not np.array_equal(tb.retro_group(v)[:c], tb.retro_group(v2)[:c]), "ретроспективные группы обязаны зависеть от всей выборки"
    assert np.bincount(tb.retro_group(np.arange(300.0)))[1:].tolist() == [100, 100, 100]


def chk_month(tb, L) -> None:
    ls, act, mi = L["ls"], L["act"], L["mi"]
    m, dl, n = tb.month_table(L), L["ls"][U] - L["ls"][U1], N
    assert close(m["contrib_pp"].sum(), delta(ls[U], ls[U1])) and close(m["sum_d"].sum(), dl.sum()), "Σ вкладов месяцев = Δ"
    for i, r in m.iterrows():
        s = mi == i
        assert close(r["sum_d"], dl[s].sum()) and r["n_days"] == s.sum() and r["n_rows"] == (s & act).sum()
        if r["active"]:
            assert close(r["delta_M"], L["dlt"][s & act].mean(), 1e-12) and r["ptp_delta"] <= 1e-12 and r["d_recon_gap"] <= 1e-12, "δ_M постоянна и воспроизводит d_t"
    bad = dict(L, F=dict(L["F"]))
    bad["F"][U] = L["F"][U].copy()
    bad["F"][U][700] *= 1.01
    bad["ls"] = AT.losses(L["rv"], bad["F"])
    try:
        tb.month_table(bad)
    except SystemExit:
        return
    raise AssertionError("месяц с непостоянной δ_M не отклонён")


def chk_ter(tb, L) -> None:
    m = tb.month_table(L)
    dt = delta(L["ls"][U], L["ls"][U1])
    t = tb.norm_ter(m, dt)
    for _, h in t.groupby("by"):
        assert close(h["contrib_pp"].sum(), dt), "Σ вкладов групп = Δ"
    a = m[m["active"]]
    neg = t[t["group"].str.startswith("δ_M < 0")].iloc[0]
    assert neg["n_months"] == (a["delta_M"] < 0).sum() and close(neg["contrib_pp"], m[m["active"] & (m["delta_M"] < 0)]["contrib_pp"].sum())
    ter = t[t["group"].isin(["1 малый", "2 средний", "3 крупный"])]
    assert ter["n_months"].sum() == len(a) and ter["n_months"].max() - ter["n_months"].min() <= 1
    assert (np.diff(ter["mean_abs_delta"].to_numpy()) > 0).all(), "терцили |δ_M| упорядочены"


def chk_clip(tb, L) -> None:
    act, hf, nz = L["act"], L["hflag"], L["nz"]
    c = tb.clip_freq(L)
    a = c[c["kind"] == "all"].iloc[0]
    assert a["n_rows"] == act.sum() and a["n_hclip"] == hf[act].sum() and a["n_zclip_elems"] == nz[act].sum() and close(a["freq_z_elems"], nz[act].sum() / (3 * act.sum()))
    for kind in ("year", "month"):
        assert c[c["kind"] == kind]["n_rows"].sum() == act.sum() and c[c["kind"] == kind]["n_hclip"].sum() == hf[act].sum()
    q, dl, dt = tb.clip_q(L), L["ls"][U] - L["ls"][U1], delta(L["ls"][U], L["ls"][U1])
    for sp, fl in (("обрезка h", hf), ("обрезка z̃ (любой из трёх)", nz > 0), ("обрезка h или z̃", hf | (nz > 0))):
        h = q[q["split"] == sp].set_index("group")
        assert close(h["contrib_pp"].sum(), dt) and h["n"].sum() == N and h.at["с обрезкой", "n"] == (act & fl).sum()
        assert close(h.at["с обрезкой", "delta_pct"], 100.0 * dl[act & fl].mean() / L["ls"][U1][act & fl].mean()) and close(h.at["вне активных строк", "delta_abs"], dl[~act].mean())


@pytest.mark.parametrize("fn", [chk_years, chk_ttable, chk_month, chk_ter, chk_clip, chk_nw, chk_pit], ids=lambda f: f.__name__)
def test_known_answer_honest(fn):
    fn(TB, make_L())


def test_dropped_date_breaks_identity_on_synthetic():
    L = make_L()
    pm = TB.SS.period_masks(pd.DatetimeIndex(L["tp"]))
    cut = dict(pm, **{"2022": pm["2022"] & ~np.asarray(pd.DatetimeIndex(L["tp"]) == DAY)})
    assert TB.contrib_gap(L["ls"][U], L["ls"][U1], pm) <= TB.TOL < TB.contrib_gap(L["ls"][U], L["ls"][U1], cut)
