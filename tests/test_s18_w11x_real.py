"""W11 MT: реальные выходы `W11_MAIN/YEARS/DBASE/COEF.csv` против `Z/EVAL_STATS.csv`, `W8/S/EVAL_TABLE.csv` и независимого пересчёта из рядов (формулы теста). Боевые файлы только читаются.
`problems_*` — детекторы над таблицами: на реальных выходах возвращают [], на подложенных (`test_s18_w11x_mut`) — непустой список."""
from __future__ import annotations

import functools
import math

import numpy as np
import pandas as pd
import pytest

import test_s18_w11x_syn as SY
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import w11x as X

REP, ROOT = X.REP, X.ROOT
EST, W8T, CKPT = REP / "Z/EVAL_STATS.csv", ROOT / "docs/otchety/harj_struct/W8/S/EVAL_TABLE.csv", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
N_OWN, H = 1045, "W11-S1cA"
IDC = ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_dm_lag5", "p_boot")
WANT = ([("main", "H-Z:U1n", H, "W9-U1n"), ("main", "H-Z:S1c", H, "W8-S1c"), ("main-ref", "H-Z:eff-S", "W8-S1c", "W8-S2n")]
        + [("family", h, H, b) for h, b in (("H-Z1", "W11-S1cAe"), ("H-Z2", "S-RCK"), ("H-ZK2", "K2"), ("H-ZK3", "K3"))]
        + [("ref", "ref|%s|%s" % (H, b), H, b) for b in ("W8-S2n", "W1-A", "S-RCD", "W6-Q1", "W6-Q2", "W4-O1a", "W8-U1", "W10-Y1", "X1", "W5-G", "K1")] + [("ref", "ref|W11-S1cAe|S-RCK", "W11-S1cAe", "S-RCK")])


def rd(p, **kw):
    return pd.read_csv(p, comment="#", **kw)


def csv_m():
    return rd(X.OUT["MAIN"])


def csv_y():
    return rd(X.OUT["YEARS"], dtype={"period": str})


def csv_db():
    return rd(X.OUT["DBASE"])


def csv_co():
    return rd(X.OUT["COEF"], dtype={"month": str})


@functools.lru_cache(maxsize=1)
def world():
    D = X.load()
    return D, X.build(D)


def classify(v: str) -> str:
    if "пользы не показала" in v:
        return "x"
    if "численно лучше, номинально не значимо" in v:
        return "l"
    if "; не подтверждено (" in v:
        return "n"
    return "c" if "подтверждено (p Холма N < 0,05 и p SPA < 0,05)" in v else "?"


def est_row(st, r):
    x = st[(st["kind"] == "reference") & (st["hypothesis"] == "ref|%s|%s" % (r["series"], r["base"]))] if r["block"] in ("main", "ref") else st[(st["window"] == "M") & (st["hypothesis"] == r["hypothesis"])]
    return x.iloc[0] if len(x) else None


def problems_main(m: pd.DataFrame, st: pd.DataFrame, w8: pd.DataFrame, N: int = N_OWN) -> list:
    out = []
    if list(zip(m["block"], m["hypothesis"], m["series"], m["base"])) != WANT:
        out.append("состав или направление строк")
    if not (m["n"] == 2198).all():
        out.append("n ≠ 2198")
    if not (m["n_holm"] == N).all():
        out.append("n_holm ≠ N ключа")
    for r in m.to_dict("records"):
        q = 100 * (r["qlike_h"] - r["qlike_b"]) / r["qlike_b"]
        if abs(q - r["delta_pct"]) > 1e-8 * max(1, abs(q)) or np.sign(q) != np.sign(r["qlike_h"] - r["qlike_b"]) or abs(r["dq_abs"] - (r["qlike_h"] - r["qlike_b"])) > 1e-12:
            out.append("Δ ≠ формуле / знак: %s" % r["hypothesis"])
        if (r["delta_pct"] < 0) != (r["p_dm"] < 0.5) or (r["delta_pct"] < 0) != (r["p_boot"] < 0.5):
            out.append("направление p ≠ знаку Δ: %s" % r["hypothesis"])
        if r["nominal"] != (r["delta_pct"] < 0 and r["p_dm"] < 0.05):
            out.append("nominal: %s" % r["hypothesis"])
        if r["block"] != "main-ref":
            f = est_row(st, r)
            if f is None:
                out.append("нет строки оценщика %s" % r["hypothesis"])
                continue
            bad = [c for c in IDC if not math.isclose(float(r[c]), float(f[c]), rel_tol=1e-11, abs_tol=0)]
            out += ["≠ строке оценщика %s: %s" % (r["hypothesis"], bad)] if bad else []
            if r["block"] == "family" and (abs(r["p_adj"] - f["p_holm_N"]) > 1e-12 or abs(r["p_spa_c"] - f["p_spa_c"]) > 1e-12):
                out.append("p Холма N / SPA семейства ≠ оценщику: %s" % r["hypothesis"])
            if r["hypothesis"] in ("H-Z1", "H-Z2") and abs(r["p_holm_wave"] - f["p_holm_wave"]) > 1e-12:
                out.append("Холм волны")
        else:
            if not (math.isclose(r["qlike_h"], w8.at[r["series"], "qlike"], rel_tol=1e-11) and math.isclose(r["qlike_b"], w8.at[r["base"], "qlike"], rel_tol=1e-11)):
                out.append("H-Z:eff-S: QLIKE ≠ W8/S/EVAL_TABLE.csv")
        if r["block"] != "family" and abs(r["p_adj"] - min(1.0, N * r["p_dm"])) > 1e-12:
            out.append("p_adj ≠ min(1, N·p): %s" % r["hypothesis"])
        if r["block"] in ("main", "family"):
            exp = "x" if not r["delta_pct"] < 0 else "c" if r["p_adj"] < 0.05 and r["p_spa_c"] < 0.05 else "n" if r["p_dm"] < 0.05 else "l"
            if classify(r["verdict"]) != exp:
                out.append("вердикт %s: %s вместо %s" % (r["hypothesis"], classify(r["verdict"]), exp))
        elif classify(r["verdict"]) == "c" or ("справочно" not in r["verdict"] and r["block"] == "ref") or ("только числа" not in r["verdict"] and r["block"] == "main-ref"):
            out.append("справочная строка с вердиктом: %s" % r["hypothesis"])
    return out


def problems_years(y: pd.DataFrame, m: pd.DataFrame, db: pd.DataFrame) -> list:
    out, d = [], m.set_index("hypothesis")
    rows = y[y["split"] == "row"]
    if set(rows["hypothesis"]) != set(d.index):
        out.append("набор гипотез диагностик")
    for h, g in rows.groupby("hypothesis"):
        for k, nrow in (("period", 10), ("half", 2)):
            s = g[g["kind"] == k]
            if len(s) != nrow or abs(s["contrib_pct"].sum() - d.at[h, "delta_pct"]) > 1e-10:
                out.append("Σ c_p ≠ Δ: %s %s" % (h, k))
        if g["sum_gap"].max() > 1e-10:
            out.append("sum_gap: %s" % h)
    b = y[y["split"] == "dbase"]
    dbar = float(db["dbar"].iloc[0])
    for k, nrow in (("period", 10), ("half", 2)):
        s = b[b["kind"] == k]
        if len(s) != nrow or abs(s["contrib_abs"].sum() - dbar) > 1e-10 or s["sum_gap"].max() > 1e-10:
            out.append("D-base: Σ c_p ≠ d̄ (%s)" % k)
    return out


def problems_dbase(db: pd.DataFrame) -> list:
    r, out = db.iloc[0], []
    if abs(r["dbar"] - (r["e_A"] - r["e_S"])) > 1e-12 or abs(r["dbar"] - (r["b_dir"] - r["b_dist"])) > 1e-12:
        out.append("тождества d̄")
    if not abs(r["p_two"] - 2 * min(r["p_one_info"], 1 - r["p_one_info"])) <= 1e-9 or abs(r["p_bonf_N"] - min(1.0, N_OWN * r["p_two"])) > 1e-12 or r["n_holm"] != N_OWN:
        out.append("двусторонний p / Бонферрони N")
    if r["n"] != 2198 or r["n_wo_day"] != 2197 or r["n_zero"] < 649 or max(abs(r[c]) for c in ("gap_eA_eS", "gap_dir_dist", "gap_periods", "gap_halves", "gap_day")) > 1e-10:
        out.append("n / n_zero / зазоры")
    return out


@pytest.fixture(scope="module")
def tabs():
    return world(), csv_m(), csv_y(), csv_db(), rd(EST), rd(W8T).set_index("series")


def test_real_main_family_ref_rows_equal_eval_stats_and_w8_table_to_12_digits(tabs):
    _, m, _, _, st, w8 = tabs
    assert problems_main(m, st, w8) == [] and len(m) == 19
    assert (m[m["block"] == "main"]["adj"] == "Холм N построчно").all() and (m[m["block"] == "ref"]["adj"] == "Бонферрони N").all() and (m[m["block"] == "family"]["adj"] == "Холм N оценщика").all()
    e = m.set_index("hypothesis").loc["H-Z:eff-S"]
    assert (e["series"], e["base"]) == ("W8-S1c", "W8-S2n") and round(e["qlike_h"], 6) == 0.211473 and round(e["qlike_b"], 6) == 0.211766 and e["delta_pct"] < 0 and np.isnan(e["p_spa_c"])


def test_independent_recompute_of_every_row_from_series(tabs):
    ((D, _), m, *_) = tabs
    tp = pd.DatetimeIndex(D["tp"])
    assert len(tp) == 2198 and (tp == SY.DAY).sum() == 1
    ql = {k: (lambda r: r - np.log(r) - 1.0)(np.asarray(D["rv"], float) / np.asarray(D["F"][k], float)) for k in set(m["series"]) | set(m["base"])}
    for r in m.itertuples():
        lh, lb = ql[r.series], ql[r.base]
        assert r.qlike_h == pytest.approx(lh.mean(), rel=1e-11) and r.qlike_b == pytest.approx(lb.mean(), rel=1e-11) and r.dq_abs == pytest.approx(lh.mean() - lb.mean(), abs=1e-14)
        assert r.delta_pct == pytest.approx(100 * (lh.mean() - lb.mean()) / lb.mean(), rel=1e-9, abs=1e-9)
        assert r.p_dm == pytest.approx(SY.own_nw(lb, lh, 8)[0], rel=1e-8) and r.p_dm_lag5 == pytest.approx(SY.own_nw(lb, lh, 5)[0], rel=1e-8)
        day = np.asarray(tp == SY.DAY)
        c = 100 * (lh[day] - lb[day]).sum() / (2198 * lb.mean())
        assert r.c_day_20220224 == pytest.approx(c, rel=1e-8, abs=1e-10) and r.delta_wo_day == pytest.approx(r.delta_pct - c, abs=1e-9)
        assert r.delta_2197 == pytest.approx(100 * (lh[~day].mean() - lb[~day].mean()) / lb[~day].mean(), rel=1e-8, abs=1e-9)
        assert r.p_dm_2197 == pytest.approx(SY.own_nw(lb[~day], lh[~day], S.nw_lag(2197))[0], rel=1e-8)
        assert bool(r.on_day) == bool(r.delta_pct < 0 and r.delta_2197 >= 0), r.hypothesis


def test_real_dbase_recomputed_from_series_by_own_formulas(tabs):
    ((D, _), _, _, db, _, _) = tabs
    ql = {k: (lambda r: r - np.log(r) - 1.0)(np.asarray(D["rv"], float) / np.asarray(D["F"][k], float)) for k in ("W11-S1cA", "W9-U1n", "W8-S1c", "W8-S2n")}
    r, dt = db.iloc[0], (ql["W11-S1cA"] - ql["W9-U1n"]) - (ql["W8-S1c"] - ql["W8-S2n"])
    assert problems_dbase(db) == []
    assert r["dbar"] == pytest.approx(dt.mean(), abs=1e-14) and r["e_A"] == pytest.approx(ql["W11-S1cA"].mean() - ql["W9-U1n"].mean(), abs=1e-14) and r["e_S"] == pytest.approx(ql["W8-S1c"].mean() - ql["W8-S2n"].mean(), abs=1e-14)
    assert r["p_two"] == pytest.approx(SY.own_two(ql["W9-U1n"] + ql["W8-S1c"], ql["W11-S1cA"] + ql["W8-S2n"], 8), rel=1e-8) and r["p_two_lag5"] == pytest.approx(SY.own_two(ql["W9-U1n"] + ql["W8-S1c"], ql["W11-S1cA"] + ql["W8-S2n"], 5), rel=1e-8)
    day = np.asarray(pd.DatetimeIndex(D["tp"]) == SY.DAY)
    assert r["c_day_20220224"] == pytest.approx(dt[day].sum() / 2198, abs=1e-15) and r["dbar_wo_day"] == pytest.approx(dt[~day].mean(), abs=1e-14) and r["n_zero"] == int((dt == 0.0).sum())
    assert (dt[:649] == 0.0).all()
    bm = dt[S.idx_for(2198)].mean(axis=1)
    assert r["p_boot_two"] == pytest.approx(min(1.0, 2 * min(np.sum(bm >= 0) + 1, np.sum(bm <= 0) + 1) / (len(bm) + 1)), rel=1e-10) and r["lo90"] == pytest.approx(np.percentile(bm, 5), rel=1e-9)
    assert r["p_one_info"] > 0.5 and r["dbar"] > 0 and r["p_two"] != r["p_one_info"], "d̄ > 0 → односторонний p > 0,5; в таблице — двусторонний"


def test_years_and_dbase_periods_sum_to_delta_and_dbar(tabs):
    _, m, y, db, _, _ = tabs
    assert problems_years(y, m, db) == [] and y["sum_gap"].max() <= 1e-10 and len(y) == 19 * 12 + 12


def test_real_coef_month_2020_08_bitwise_correlation_by_months_p0_not_compared(tabs):
    ((D, _), _, _, _, _, _) = tabs
    co, fr = csv_co(), D["frames"]
    mo, sm = co[co["split"] == "month"].reset_index(drop=True), co[co["split"] == "summary"].reset_index(drop=True)
    assert len(mo) == 75 and mo["month"].iloc[0] == "2020-08" and list(sm["coef"]) == ["p1", "p2", "p3", "p4", "p5", "p6", "k"] and (sm["months"] == 75).all() and "p0_diff" not in co.columns
    d0 = pd.DatetimeIndex(D["d"])
    i = int(np.flatnonzero((d0.strftime("%Y-%m") == "2020-08") & np.isfinite(fr[H]["p1"].to_numpy(float)))[0])
    for c in ("p1", "p2", "p3", "p4", "p5", "p6", "k"):
        assert fr[H].at[i, c] == fr["W8-S1c"].at[i, c], "месяц включения: S1cA = W8-S1c побитно"
        assert mo.at[0, c + "_h"] == pytest.approx(fr[H].at[i, c], rel=1e-11, abs=1e-14)
    assert (mo["p0_h"] == 0.0).all()
    for c in ("p1", "p2", "p3", "p4", "p5", "p6", "k"):
        a, b = mo[c + "_h"].to_numpy(float), mo[c + "_b"].to_numpy(float)
        s = sm[sm["coef"] == c].iloc[0]
        assert s["corr"] == pytest.approx(np.corrcoef(a, b)[0, 1], abs=1e-10) and s["mean_diff"] == pytest.approx((a - b).mean(), abs=1e-12) and s["sd_h"] == pytest.approx(a.std(ddof=1), abs=1e-12)
        assert s["same_sign"] == pytest.approx(np.mean(np.sign(a) == np.sign(b))) and np.allclose(mo[c + "_diff"], a - b, atol=1e-11)


def test_check_real_ok_reads_only_and_repeated_write_refused(capsys):
    before = X.sha_files(world()[0])
    assert X.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "совпадают" in out and "check: ok" in out
    with pytest.raises(SystemExit, match="уже есть"):
        X.main(["--write"])
    assert X.sha_files(world()[0]) == before and X.main([]) == 2 and len(before) >= 14
