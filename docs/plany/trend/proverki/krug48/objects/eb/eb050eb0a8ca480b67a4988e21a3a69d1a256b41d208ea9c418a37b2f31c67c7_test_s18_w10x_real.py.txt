"""W10 MT: реальные выходы `W10_MAIN.csv` / `W10_YEARS.csv` против `Y/EVAL_STATS.csv` и независимого пересчёта из рядов (формулы теста, не код модуля). Боевые файлы только читаются.
`problems_*` — детекторы над таблицами: на реальных выходах возвращают [], на подложенных (`test_s18_w10x_mut`) — непустой список."""
from __future__ import annotations

import functools
import math

import numpy as np
import pandas as pd
import pytest

import test_s18_w10x_syn as SY
from models_v2.s18 import w10x as X

REP, ROOT = X.REP, X.ROOT
EST, CKPT, TRIALS = REP / "Y/EVAL_STATS.csv", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"
N_OWN = 1043
IDC = ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_dm_lag5", "p_boot")
MAIN3 = (("H-Y:U1n", "W9-U1n"), ("H-Y:S2n", "W8-S2n"), ("H-Y:S1c", "W8-S1c"))
FAM5 = (("H-Y1", "W10-Y1l"), ("H-Y2", "S-RCK"), ("H-YK2", "K2"), ("H-YK3", "K3"), ("H-Y1c1", "W10-Y1e"))
REF10 = (("W10-Y1", "S-RCD"), ("W10-Y1", "W1-A"), ("W10-Y1", "W6-Q1"), ("W10-Y1", "W6-Q2"), ("W10-Y1", "W4-O1a"), ("W10-Y1", "W8-U1"), ("W10-Y1", "X1"), ("W10-Y1", "W5-G"),
         ("W10-Y1", "K1"), ("W10-Y1l", "S-RCK"))


def rd(p, **kw):
    return pd.read_csv(p, comment="#", **kw)


def csv_m():
    return rd(X.OUT["MAIN"])


def csv_y():
    return rd(X.OUT["YEARS"], dtype={"period": str})


@functools.lru_cache(maxsize=1)
def world():
    D = X.load()
    return D, *X.build(D)


def est_row(st, r):
    x = st[(st["kind"] == "reference") & (st["hypothesis"] == "ref|W10-Y1|" + r["base"])] if r["block"] == "main" else st[(st["window"] == "M") & (st["hypothesis"] == r["hypothesis"])]
    return x.iloc[0] if len(x) else None


def classify(v: str) -> str:
    if "пользы не показала" in v:
        return "x"
    if "численно лучше, номинально не значимо" in v:
        return "l"
    if "; не подтверждено (" in v:
        return "n"
    return "c" if "подтверждено (p Холма N < 0,05 и p SPA < 0,05)" in v else "?"


def problems_main(m: pd.DataFrame, st: pd.DataFrame, N: int = N_OWN) -> list:
    out = []
    want = [("main", h, "W10-Y1", b) for h, b in MAIN3] + [("family", h, "W10-Y1", b) for h, b in FAM5] + [("ref", "ref|%s|%s" % t, *t) for t in REF10] + [("ref-extra", "H-Y:Q-L", "W9-U1n", "W10-Y1l")]
    if list(zip(m["block"], m["hypothesis"], m["series"], m["base"])) != want:
        out.append("состав или направление строк (технической строки нет, база Y1 не бывает)")
    if not (m["n"] == 2198).all():
        out.append("n ≠ 2198")
    if not (m["n_holm"] == N).all():
        out.append("n_holm ≠ N ключа")
    for r in m.itertuples():
        r = r._asdict()
        q = 100 * (r["qlike_h"] - r["qlike_b"]) / r["qlike_b"]
        if abs(q - r["delta_pct"]) > 1e-8 * max(1, abs(q)) or np.sign(q) != np.sign(r["qlike_h"] - r["qlike_b"]):
            out.append("Δ ≠ формуле / знак: %s" % r["hypothesis"])
        if (r["delta_pct"] < 0) != (r["p_dm"] < 0.5) or (r["delta_pct"] < 0) != (r["p_boot"] < 0.5):
            out.append("направление p ≠ знаку Δ: %s" % r["hypothesis"])
        if r["nominal"] != (r["delta_pct"] < 0 and r["p_dm"] < 0.05):
            out.append("nominal: %s" % r["hypothesis"])
        if r["block"] != "ref-extra":
            f = est_row(st, r)
            if f is None:
                out.append("нет строки оценщика для %s" % r["hypothesis"])
                continue
            bad = [c for c in IDC if not math.isclose(float(r[c]), float(f[c]), rel_tol=1e-11, abs_tol=0)]  # 12 значащих цифр записи CSV → ≤ 5e-12 относительно
            if bad:
                out.append("≠ строке оценщика %s: %s" % (r["hypothesis"], bad))
            if r["block"] == "family" and (abs(r["p_adj"] - f["p_holm_N"]) > 1e-12 or abs(r["p_spa_c"] - f["p_spa_c"]) > 1e-12):
                out.append("p Холма N / SPA семейства ≠ оценщику: %s" % r["hypothesis"])
            if r["block"] == "family" and r["hypothesis"] in ("H-Y1", "H-Y2") and abs(r["p_holm_wave"] - f["p_holm_wave"]) > 1e-12:
                out.append("Холм волны")
        if r["block"] != "family" and abs(r["p_adj"] - min(1.0, N * r["p_dm"])) > 1e-12:
            out.append("p_adj ≠ min(1, N·p): %s" % r["hypothesis"])
        if r["block"] in ("main", "family"):
            c = classify(r["verdict"])
            exp = "x" if not r["delta_pct"] < 0 else "c" if r["p_adj"] < 0.05 and r["p_spa_c"] < 0.05 else "n" if r["p_dm"] < 0.05 else "l"
            if c != exp:
                out.append("вердикт %s: %s вместо %s" % (r["hypothesis"], c, exp))
        elif classify(r["verdict"]) == "c" or "справочно" not in r["verdict"]:
            out.append("справочная строка с вердиктом: %s" % r["hypothesis"])
    return out


def problems_years(y: pd.DataFrame, m: pd.DataFrame) -> list:
    out, d = [], m[m["c_day_20220224"].notna()].set_index("hypothesis")
    if set(y["hypothesis"]) != set(d.index):
        out.append("набор гипотез диагностик")
    for h, g in y.groupby("hypothesis"):
        D_ = d.at[h, "delta_pct"]
        for k in ("period", "half"):
            s = g[(g["split"] == "period") & (g["kind"] == k)]
            if len(s) != (10 if k == "period" else 2) or abs(s["contrib_pct"].sum() - D_) > 1e-10:
                out.append("Σ c_p ≠ Δ: %s %s" % (h, k))
        s = g[g["split"] == "rv_pit"]
        if sorted(s["period"]) != ["hi", "lo", "mid", "na"] or abs(s["contrib_pct"].sum() - D_) > 1e-10 or s["n"].sum() != 2198 or abs(s["share_dates"].sum() - 1) > 1e-12:
            out.append("Σ c_g ≠ Δ или группы: %s" % h)
        if g["sum_gap"].max() > 1e-10 or not (g["delta_total_pct"].sub(D_).abs() < 1e-9).all():
            out.append("sum_gap / Δ в YEARS: %s" % h)
    return out


@pytest.fixture(scope="module")
def tabs():
    return world(), csv_m(), csv_y(), rd(EST)


def test_real_main_family_ref_rows_equal_eval_stats_to_12_digits(tabs):
    _, m, _, st = tabs
    assert problems_main(m, st) == [] and len(m) == 19
    assert (m[m["block"] == "main"]["adj"] == "Холм N построчно").all() and (m[m["block"] == "ref"]["adj"] == "Бонферрони N").all()


def test_h_y_u1n_q_l_and_saved_qlikes_of_plan(tabs):
    _, m, _, st = tabs
    R = m.set_index("hypothesis")
    assert [round(R.at[h, "qlike_b"], 6) for h in ("H-Y:U1n", "H-Y:S2n", "H-Y:S1c")] == [0.211398, 0.211766, 0.211473]
    q = R.loc["H-Y:Q-L"]
    assert (q["series"], q["base"], q["block"]) == ("W9-U1n", "W10-Y1l", "ref-extra") and q["delta_pct"] < 0 and round(q["qlike_h"], 6) == 0.211398
    assert q["delta_pct"] == pytest.approx(100 * (q["qlike_h"] - q["qlike_b"]) / q["qlike_b"], rel=1e-9) and "H-Y:Q-L" not in set(st["hypothesis"])
    assert not m["hypothesis"].str.contains("W10-Y1e|", regex=False).any() and "H-Y:W10-Y1e|W10-Y1" in set(st["hypothesis"]), "техническая строка есть у оценщика, в MAIN её нет"


def test_independent_recompute_of_every_row_from_series(tabs):
    (D, _, _), m, _, _ = tabs
    tp = pd.DatetimeIndex(D["tp"])
    assert len(tp) == 2198 and (tp == SY.DAY).sum() == 1
    ql = {k: SY.own_ql(D["rv"], D["F"][k]) for k in set(m["series"]) | set(m["base"])}
    for r in m.itertuples():
        lh, lb = ql[r.series], ql[r.base]
        assert r.qlike_h == pytest.approx(lh.mean(), rel=1e-11) and r.qlike_b == pytest.approx(lb.mean(), rel=1e-11)
        assert r.delta_pct == pytest.approx(100 * (lh.mean() - lb.mean()) / lb.mean(), rel=1e-9, abs=1e-9)
        assert r.p_dm == pytest.approx(SY.own_nw(lb, lh, 8)[0], rel=1e-8) and r.p_dm_lag5 == pytest.approx(SY.own_nw(lb, lh, 5)[0], rel=1e-8)


def test_independent_recompute_day_concentration_and_price_columns(tabs):
    (D, _, _), m, y, _ = tabs
    tp, rv, ls = pd.DatetimeIndex(D["tp"]), np.asarray(D["rv"], float), {}
    day = np.asarray(tp == SY.DAY)
    q90, q10 = zip(*[SY.own_thr(rv, tp, np.asarray(D["d"]), i) for i in range(2198)])
    gr = np.where(np.isnan(q90), "na", np.where(rv > np.array(q90), "hi", np.where(rv < np.array(q10), "lo", "mid")))
    for r in m[m["c_day_20220224"].notna()].itertuples():
        for k in (r.series, r.base):
            ls[k] = ls.get(k, SY.own_ql(rv, D["F"][k]))
        lh, lb = ls[r.series], ls[r.base]
        c = 100 * (lh[day] - lb[day]).sum() / (2198 * lb.mean())
        assert r.c_day_20220224 == pytest.approx(c, rel=1e-8, abs=1e-10) and r.delta_wo_day == pytest.approx(r.delta_pct - c, abs=1e-9)
        assert r.delta_2197 == pytest.approx(100 * (lh[~day].mean() - lb[~day].mean()) / lb[~day].mean(), rel=1e-8, abs=1e-9)
        assert r.on_day == bool(r.delta_pct < 0 and r.delta_2197 >= 0)
        g = lb - lh
        o, G = np.argsort(-g, kind="stable"), g.sum()
        for key, k in (("share_top1", 22), ("share_top5", 110)):
            assert (getattr(r, key) == pytest.approx(g[o[:k]].sum() / G, rel=1e-8)) if G > 0 else math.isnan(getattr(r, key))
        for key, k in (("delta_wo_top1", 22), ("delta_wo_top5", 110)):
            keep = np.ones(2198, bool)
            keep[o[:k]] = False
            assert getattr(r, key) == pytest.approx(100 * (lh[keep].mean() - lb[keep].mean()) / lb[keep].mean(), rel=1e-8, abs=1e-9)
        mon = pd.Series(g).groupby(tp.strftime("%Y-%m")).sum().sort_values(ascending=False, kind="stable")
        assert (r.share_top3m == pytest.approx(mon.iloc[:3].sum() / G, rel=1e-8) and r.months_top3 == "|".join(mon.index[:3])) if G > 0 else math.isnan(r.share_top3m)
        pr = y[(y["hypothesis"] == r.hypothesis) & (y["split"] == "rv_pit")].set_index("period")
        for gname in ("hi", "mid", "lo", "na"):
            assert pr.at[gname, "n"] == (gr == gname).sum()
            assert pr.at[gname, "contrib_pct"] == pytest.approx(100 * (lh - lb)[gr == gname].sum() / (2198 * lb.mean()), rel=1e-8, abs=1e-10)


def test_years_and_price_groups_sum_to_delta_in_every_diagnostic_row(tabs):
    _, m, y, _ = tabs
    assert problems_years(y, m) == [] and len(y) == 9 * 16 and (m["c_day_20220224"].notna().sum() == 9) and y["sum_gap"].max() <= 1e-10


def test_check_real_ok_reads_only_and_repeated_write_refused(capsys):
    before = X.sha_tree(REP, CKPT, TRIALS)
    assert X.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "совпадают" in out and "check: ok" in out
    with pytest.raises(SystemExit, match="уже есть"):
        X.main(["--write"])
    assert X.sha_tree(REP, CKPT, TRIALS) == before and X.main([]) == 2
