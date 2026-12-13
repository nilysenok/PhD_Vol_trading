"""W11 MT: итоговые таблицы W11 (`w11x*`) на синтетике с известным ответом (seeds 87101–87109, мои; реальная RV не читается). Формулы теста (DM по Ньюи–Уэсту, ln-потеря, двусторонний p) — не вызовы проверяемого кода.
`chk_*` — детекторы: на честном модуле молчат, на мутанте (копия исходника, см. `test_s18_w11x_mut`) поднимают AssertionError или SystemExit."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import w10x_diag as DG
from models_v2.s18 import w11x_dbase as DBM
from models_v2.s18 import w11x_doc as DOCM

N_D, EARLY, N_OWN = 2198, 649, 1045
DAY = pd.Timestamp("2022-02-24")


def must_exit(fn):
    """Отказ записи (SystemExit) обязателен; иначе AssertionError — детектор мутанта не должен зависеть от pytest.Failed (BaseException)."""
    try:
        fn()
    except SystemExit:
        return
    raise AssertionError("отказа нет")


def own_nw(lb, lh, lag):
    """p DM односторонний «h лучше b»: d = l_b − l_h, Бартлетт; z = mean/√var."""
    d = np.asarray(lb, float) - np.asarray(lh, float)
    n, u = len(d), d - d.mean()
    lrv = float((u * u).sum()) / n + sum(2 * (1 - k / (lag + 1)) * float((u[k:] * u[:-k]).sum()) / n for k in range(1, lag + 1))
    z = float(d.mean()) / math.sqrt(lrv / n)
    return 0.5 * math.erfc(z / math.sqrt(2)), z


def own_two(lb, lh, lag):
    return math.erfc(abs(own_nw(lb, lh, lag)[1]) / math.sqrt(2))


def calendar(n=N_D):
    tp = pd.bdate_range("2018-01-04", periods=n)
    d = tp.to_series().shift(1)
    d.iloc[0] = tp[0] - pd.offsets.BDay(1)
    return tp, pd.DatetimeIndex(d.to_numpy())


def dworld(seed=87101, mx=-0.004, my=-0.0015, base_shift=0.003):
    """Четыре ряда потерь: S2n = base; S1c = base + y; U1n = base + b (после EARLY); S1cA = U1n + x. До EARLY все четыре равны S-RCK побитно."""
    g = np.random.default_rng(seed)
    late = np.arange(N_D) >= EARLY
    base = 0.2 + 0.05 * g.random(N_D)
    x = np.where(late, mx + 0.02 * (g.random(N_D) - 0.5), 0.0)
    y = np.where(late, my + 0.02 * (g.random(N_D) - 0.5), 0.0)
    u = base + np.where(late, base_shift * g.random(N_D), 0.0)
    return {DBM.S2: base, DBM.S1: base + y, DBM.U: u, DBM.H: u + x}


def own_dt(ls):
    return (ls[DBM.H] - ls[DBM.U]) - (ls[DBM.S1] - ls[DBM.S2])


def test_row_delta_pct_and_dm_direction_known_answer():
    g = np.random.default_rng(87102)
    lb = 0.2 + 0.05 * g.random(600)
    lh = lb - 0.004 + 0.02 * (g.random(600) - 0.5)
    tp, _ = calendar(600)
    ls, allm = {"h": lh, "b": lb}, np.ones(600, bool)
    r, rv = AT._row("main", "M", "x", "h", "b", ls, tp, allm), AT._row("main", "M", "x", "b", "h", ls, tp, allm)
    assert r["delta_pct"] == pytest.approx(100 * (lh.mean() - lb.mean()) / lb.mean(), rel=1e-12) and r["delta_pct"] < 0
    p, z = own_nw(lb, lh, S.nw_lag(600))
    assert z > 0 and r["p_dm"] == pytest.approx(p, rel=1e-9) and r["p_dm"] < 0.5
    assert rv["delta_pct"] > 0 and rv["p_dm"] > 0.5 and rv["p_dm"] == pytest.approx(own_nw(lh, lb, S.nw_lag(600))[0], rel=1e-9)
    assert (1 - rv["p_boot"]) != r["p_boot"], "p бутстрапа не 1 − p обратной строки (№ 193)"


@pytest.mark.parametrize("p,n,want", [(0.00003, 1045, 0.03135), (0.0004, 1045, 0.418), (0.01, 1045, 1.0), (0.0004, 1043, 0.4172), (0.0004, 30, 0.012)])
def test_holm_min_one_n_p_known_answers(p, n, want):
    got = float(S.holm_n([p], n)[0])
    assert got == pytest.approx(min(1.0, n * p), rel=1e-12) and got == pytest.approx(want, rel=2e-3), "N — из ключа, не число строк"


def chk_verdict(M):
    ok = lambda *a: M.verdict(*a).startswith("подтверждено")  # noqa: E731
    assert ok(-1.0, 0.01, 0.01, 0.01) and not ok(-1.0, 0.01, 0.0501, 0.01) and not ok(-1.0, 0.01, 0.01, 0.05)
    assert not ok(-1.0, 0.01, 0.06, 0.01) and not ok(-1.0, 0.01, 0.01, 0.06) and not ok(0.1, 0.0, 0.0, 0.0) and not ok(0.0, 0.0, 0.0, 0.0)
    assert M.verdict(0.1, 0.0, 0.0, 0.0).startswith("пользы не показала") and "номинально" in M.verdict(-1.0, 0.04, 0.5, 0.5) and "не подтверждено" in M.verdict(-1.0, 0.04, 0.5, 0.5)
    assert "численно лучше, номинально не значимо" in M.verdict(-1.0, 0.3, 1.0, 1.0)
    assert M.verdict(-1.0, 0.3, 1.0, 1.0, "имя").startswith("имя: ")


def test_verdict_confirmed_only_when_delta_negative_holm_and_spa_below_005():
    chk_verdict(DOCM)


def chk_ident(M):
    r = dict(qlike_h=0.2, qlike_b=0.21, delta_pct=-4.7, lo90=-6.0, hi90=-3.0, p_dm=0.04, p_dm_lag5=0.05, p_boot=0.03, n=2198)
    f_ = dict(r, p_dm=float("%.12g" % r["p_dm"]))
    M.ident(r, f_, "x")
    for k, v in (("p_dm", r["p_dm"] + 1e-6), ("delta_pct", -4.7001), ("p_boot", 0.031), ("n", 2197), ("qlike_h", 0.2000001)):
        must_exit(lambda: M.ident(dict(r, **{k: v}), f_, "x"))
    tb = pd.DataFrame({"qlike": [0.211472782062, 0.21176646936]}, index=["W8-S1c", "W8-S2n"])
    row = dict(series="W8-S1c", base="W8-S2n", qlike_h=0.211472782062, qlike_b=0.21176646936)
    M.ident_table(row, tb)
    for k in ("qlike_h", "qlike_b"):
        must_exit(lambda: M.ident_table(dict(row, **{k: row[k] * (1 + 1e-9)}), tb))


def test_ident_12_digits_pass_and_any_real_difference_refused():
    chk_ident(DOCM)


def chk_core(M):
    """d̄ из дневных потерь (не из Δ %), двусторонний p, интервал, тождества — известный ответ по независимым формулам."""
    for seed, mx in ((87103, -0.004), (87104, 0.003)):
        ls = dworld(seed, mx=mx)
        dt, r = own_dt(ls), M.core(ls)
        assert abs(r["dbar"] - dt.mean()) <= 1e-15 and np.allclose(r["dt"], dt, rtol=0, atol=1e-15)
        p1, z = own_nw(ls[DBM.U] + ls[DBM.S1], ls[DBM.H] + ls[DBM.S2], 8)
        assert abs(r["p_one"] - p1) <= 1e-9 * max(p1, 1e-9) and abs(r["z"] - z) <= 1e-9 and r["lag"] == 8
        assert abs(r["p_two"] - math.erfc(abs(z) / math.sqrt(2))) <= 1e-12 and abs(r["p_two"] - 2 * min(p1, 1 - p1)) <= 1e-9
        assert (r["dbar"] > 0) == (r["p_one"] > 0.5) and r["p_two"] < 0.05, "односторонний p в этом мире > 0,95 при d̄ > 0 / мал при d̄ < 0 — двусторонний обязан быть мал"
        bm = dt[S.idx_for(N_D)].mean(axis=1)
        want = min(1.0, 2 * min(np.sum(bm >= 0) + 1, np.sum(bm <= 0) + 1) / (len(bm) + 1))
        assert abs(r["p_boot2"] - want) <= 1e-15 and abs(r["lo90"] - np.percentile(bm, 5)) <= 1e-15 and r["lo90"] <= r["dbar"] <= r["hi90"]
        q = {k: ls[k].mean() for k in ls}
        assert abs(r["eA"] - (q[DBM.H] - q[DBM.U])) <= 1e-15 and abs(r["eS"] - (q[DBM.S1] - q[DBM.S2])) <= 1e-15
        assert abs(r["dbar"] - ((q[DBM.H] - q[DBM.U]) - (q[DBM.S1] - q[DBM.S2]))) <= 1e-15 and abs(r["dbar"] - ((q[DBM.H] - q[DBM.S1]) - (q[DBM.U] - q[DBM.S2]))) <= 1e-15
        assert abs(r["mean_d"] + r["dbar"]) <= 1e-15
        pct = 100 * (q[DBM.H] - q[DBM.U]) / q[DBM.U] - 100 * (q[DBM.S1] - q[DBM.S2]) / q[DBM.S2]
        assert abs(pct - r["dbar"]) > 1e-3, "мир различает d̄ и разность Δ %"
    z0 = M.core(dworld(87105, mx=-0.0015, my=-0.0015))
    assert z0["p_two"] > 0.05


def test_dbase_core_known_answer_two_sided_p_bootstrap_and_not_pct_difference():
    chk_core(DBM)


def chk_rows(M):
    ls, (tp, d) = dworld(87106), calendar()
    row, yrs = M.dbase_rows(ls, tp, d, N_OWN)
    dt, n = own_dt(ls), N_D
    day = np.asarray(tp == DAY)
    assert abs(row["dbar"] - dt.mean()) <= 1e-15 and row["n_holm"] == N_OWN and row["n_zero"] >= EARLY and row["n"] == n
    assert abs(row["p_bonf_N"] - min(1.0, N_OWN * row["p_two"])) <= 1e-15 and abs(row["p_two"] - own_two(ls[M.U] + ls[M.S1], ls[M.H] + ls[M.S2], 8)) <= 1e-9
    assert abs(row["c_day_20220224"] - dt[day].sum() / n) <= 1e-18 and abs(row["dbar_wo_day"] - dt[~day].mean()) <= 1e-15 and row["n_wo_day"] == n - 1
    assert abs(row["p_two_wo_day"] - own_two((ls[M.U] + ls[M.S1])[~day], (ls[M.H] + ls[M.S2])[~day], S.nw_lag(n - 1))) <= 1e-9
    act = np.asarray(d >= pd.Timestamp(M.ACTIVE_FROM))
    assert row["n_active"] == act.sum() and abs(row["dbar_active"] - dt[act].mean()) <= 1e-15
    assert abs(row["e_A"] - row["e_S"] - row["dbar"]) <= 1e-12 and abs(row["b_dir"] - row["b_dist"] - row["dbar"]) <= 1e-12
    per = [y for y in yrs if y["kind"] == "period"]
    assert abs(sum(y["contrib_abs"] for y in per) - dt.mean()) <= 1e-12 and abs(sum(y["contrib_abs"] for y in yrs if y["kind"] == "half") - dt.mean()) <= 1e-12
    y20 = next(y for y in per if y["period"] == "2020")
    assert abs(y20["contrib_abs"] - dt[np.asarray(tp.year == 2020)].sum() / n) <= 1e-15
    # выброшенная дата ломает суммы вкладов (независимо от модуля)
    assert abs(np.delete(dt, 1000).sum() / n - dt.mean()) > 1e-12
    for bad in (lambda: M.dbase_rows({k: v[1:] for k, v in ls.items()}, tp[1:], d[1:], N_OWN), lambda: M.dbase_rows(dict(ls, **{M.H: ls[M.H] + np.where(np.arange(n) == 5, 1e-3, 0.0)}), tp, d, N_OWN)):
        must_exit(bad)


def test_dbase_rows_known_answer_identities_day_and_periods_and_refusals():
    chk_rows(DBM)


def test_year_and_day_contributions_sum_to_delta_known_answer():
    g = np.random.default_rng(87107)
    tp, _ = calendar()
    lb = 0.2 + 0.05 * g.random(N_D)
    lh = lb - 0.003 + 0.02 * (g.random(N_D) - 0.5)
    ls, delta = {"h": lh, "b": lb}, 100 * (lh.mean() - lb.mean()) / lb.mean()
    rows = DG.year_rows(tp, ls, "x", "h", "b")
    for kind, nrow in (("period", 10), ("half", 2)):
        s = [r for r in rows if r["kind"] == kind]
        assert len(s) == nrow and abs(sum(r["contrib_pct"] for r in s) - delta) <= 1e-10
    c24 = next(r for r in rows if r["period"] == "2024")["contrib_pct"]
    m24 = np.asarray(tp.year == 2024)
    assert c24 == pytest.approx(100 * (lh - lb)[m24].sum() / (N_D * lb.mean()), rel=1e-9)
    dc = DG.day_cols(ls, "h", "b", tp, delta)
    day = np.asarray(tp == DAY)
    c = 100 * (lh - lb)[day].sum() / (N_D * lb.mean())
    assert dc["c_day_20220224"] == pytest.approx(c, rel=1e-9) and dc["delta_wo_day"] == pytest.approx(delta - c, abs=1e-9)
    assert dc["delta_2197"] == pytest.approx(100 * (lh[~day].mean() - lb[~day].mean()) / lb[~day].mean(), rel=1e-9)
    kept = np.delete(np.arange(N_D), 1000)
    rd = DG.year_rows(tp[kept], {"h": lh[kept], "b": lb[kept]}, "x", "h", "b")
    assert abs(sum(r["contrib_pct"] for r in rd if r["kind"] == "period") - delta) > 1e-10, "выброшенная дата ломает Σ c_p = Δ"


def coef_world(seed=87108, n_mon=None):
    g = np.random.default_rng(seed)
    d = pd.bdate_range("2018-01-04", periods=N_D)
    mon, act = d.strftime("%Y-%m"), np.asarray(d >= pd.Timestamp(DBM.ACTIVE_FROM))
    um = sorted(set(mon[act]))
    B0 = {m: g.normal(0, 0.2, 7) for m in um}
    A0 = {m: B0[m] + g.normal(0, 0.05, 7) for m in um}
    c0 = {m: g.normal() for m in um}

    def frame(src, p0):
        df = pd.DataFrame(np.nan, index=range(N_D), columns=["p0"] + DBM.COLS + ["fit_start", "fit_spread", "fit_grad"])
        for i in np.flatnonzero(act):
            df.loc[i, DBM.COLS], df.loc[i, "p0"], df.loc[i, ["fit_start", "fit_spread", "fit_grad"]] = src[mon[i]], p0(mon[i]), (0.0, 1e-13, 1e-13)
        return df
    return d, act, um, A0, B0, frame(A0, lambda m: 0.0), frame(B0, lambda m: c0[m])


def chk_coef(M):
    d, act, um, A0, B0, fh, fb = coef_world()
    co = M.coef_table(fh, fb, fh.copy(), d)
    sm = co[co["split"] == "summary"].reset_index(drop=True)
    ka, kb = np.array([A0[m] for m in um]), np.array([B0[m] for m in um])
    assert list(sm["coef"]) == list(DBM.COLS), "p0 в сводке нет"
    for j in range(7):
        assert abs(sm.loc[j, "corr"] - np.corrcoef(ka[:, j], kb[:, j])[0, 1]) <= 1e-12 and abs(sm.loc[j, "mean_diff"] - (ka[:, j] - kb[:, j]).mean()) <= 1e-12
        assert abs(sm.loc[j, "sd_h"] - ka[:, j].std(ddof=1)) <= 1e-12 and sm.loc[j, "months"] == len(um)
    rowc = [float(np.corrcoef(fh.loc[act, c].to_numpy(float), fb.loc[act, c].to_numpy(float))[0, 1]) for c in DBM.COLS]
    assert max(abs(a - b) for a, b in zip(rowc, sm["corr"])) > 1e-9, "корреляция по месяцам ≠ по строкам дат"
    mo = co[co["split"] == "month"]
    assert len(mo) == len(um) and "p0_diff" not in co.columns and np.all(mo["p0_h"] == 0.0)
    i5 = int(np.flatnonzero(act)[5])
    f1b = fh.copy()
    first = np.flatnonzero(act & (d.strftime("%Y-%m") == um[0]))
    f1b.loc[first, "p1"] = np.nextafter(f1b.loc[first, "p1"].to_numpy(float), np.inf)  # весь месяц включения на 1 ulp: «непостоянства в месяце» нет, различает только тождество
    fh0 = fh.copy()
    fh0.loc[i5, "p2"] += 1e-6
    for a, b, c in ((fh, fb, f1b), (fh0, fb, fh), (fh.assign(p0=0.1), fb, fh)):
        must_exit(lambda: M.coef_table(a, b, c, d))


def test_coef_summary_by_months_known_answer_and_refusals():
    chk_coef(DBM)


def chk_scan(M):
    assert not M.scan("не новый метод; S-RCK и W1-A не заменяются; победитель не называется; не строгий факторный эксперимент")
    for b in ("Это новый метод.", "Новый Метод", "строгий факторный эксперимент", "Замена S-RCK", "заменяет W1-A", "сумма Δ %", "победитель W11", "Победителем"):
        assert M.scan(b), b


def test_scanner_of_forbidden_phrases_case_insensitive_and_negation_allowed():
    chk_scan(DOCM)
