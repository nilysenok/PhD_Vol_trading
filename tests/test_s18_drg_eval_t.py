"""RG, T3, `drg_eval_t.py` (STAT_PLAN разд. 2–8, 11): известные ответы таблиц на синтетике и мутанты (копии в scratchpad, `s18_drg_eval_helpers.mutant`).
Реальных рядов RG нет: мир `tw()` (точные Q у W9, K2, K3) и малые руками посчитанные миры. Классы: № 103, 125, 140, 158, 160, 193 (`mutations.md`)."""
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_drg_eval_helpers import SEED, mutant, small_world, tp_index, tw  # noqa: E402
from models_v2.s18 import a_eval_stat as S  # noqa: E402
from models_v2.s18 import drg_eval_t as T  # noqa: E402

E, R, DRE, DRR, W9 = T.RGE, T.RGR, T.DRE, T.DRR, T.W9


def holm(p):
    """Независимая реализация step-down Холма (Холм 1979): m = len(p), монотонность по возрастанию p."""
    p = np.asarray(p, float)
    m, o = len(p), np.argsort(p, kind="stable")
    adj = np.minimum(1.0, (m - np.arange(m)) * p[o])
    adj = np.maximum.accumulate(adj)
    out = np.empty(m)
    out[o] = adj
    return out


def hand_ls(n=300):
    rng = np.random.default_rng(SEED + 2)
    b = rng.gamma(2.0, 0.1, n) + 0.05
    return {W9: b, DRE: b.copy(), DRR: b.copy(), E: 0.9 * b, R: 0.8 * b, T.RGS: 0.95 * b, "K1": 1.5 * b, "K2": 1.2 * b, "K3": 1.1 * b}, tp_index(n)


@pytest.fixture(scope="module")
def hand():
    ls, tp = hand_ls()
    return ls, tp, T.main_rows(ls, tp, 1098)


# ---------- main_rows: строки, знак, база процента ----------

def test_eight_rows_order_names_and_no_w15_verdict_columns(hand):
    m = hand[2]
    assert list(m["hypothesis"]) == ["H-RG:DRe", "RG-e:W9", "RG-e:K1", "RG-e:K2", "RG-e:K3", "RG-r:DRr", "RG-e:RG-r", "RG-e:RG-s"]
    assert list(m["series"]) == [E, E, E, E, E, R, E, E] and list(m["base"]) == [DRE, W9, "K1", "K2", "K3", DRR, R, T.RGS]
    assert not [c for c in m.columns if c in ("verdict", "confirmed_05", "confirmed_10", "confirmed_01") or c.startswith("nominal_")]
    assert list(m["block"]) == ["6а"] + ["6б"] * 7 and all(m["n"] == 300)


def test_known_answer_delta_hand_computed_sign_and_base(hand):
    """Δ % = 100·(Q_h/Q_b − 1) от Q базы; минус — h лучше. Ответ — рукой: h = 0,9 b; контроли 0,8 b, 0,95 b; K = 1,5 / 1,2 / 1,1 b."""
    m = hand[2].set_index("hypothesis")
    want = {"H-RG:DRe": -10.0, "RG-e:W9": -10.0, "RG-e:K1": 100 * (0.9 / 1.5 - 1), "RG-e:K2": -25.0, "RG-e:K3": 100 * (0.9 / 1.1 - 1), "RG-r:DRr": -20.0, "RG-e:RG-r": 12.5, "RG-e:RG-s": 100 * (0.9 / 0.95 - 1)}
    for k, v in want.items():
        assert m.loc[k, "delta_pct"] == pytest.approx(v, abs=1e-10), k
    ls = hand_ls()[0]
    for k, row in m.iterrows():
        assert row["delta_abs"] == pytest.approx(ls[row["series"]].mean() - ls[row["base"]].mean(), abs=1e-14)
        assert row["qlike_h"] == pytest.approx(ls[row["series"]].mean(), abs=1e-14) and row["qlike_b"] == pytest.approx(ls[row["base"]].mean(), abs=1e-14)
    assert m.loc["RG-e:RG-r", "delta_abs"] > 0 and m.loc["H-RG:DRe", "delta_abs"] < 0     # R7: RG-e хуже RG-r — знак плюс, p DM «RG-e лучше» не мал
    assert m.loc["RG-e:RG-r", "p_dm"] > 0.5 and m.loc["H-RG:DRe", "p_dm"] < 1e-6


def test_interval_90_pct_known_answer_from_independent_bootstrap(hand):
    ls, tp, m = hand
    idx = S.idx_for(len(tp))
    for r in m.itertuples():
        bm = (ls[r.series] - ls[r.base])[idx].mean(axis=1)
        lo, hi = np.percentile(bm, [5, 95])
        assert r.lo90_abs == pytest.approx(lo, abs=1e-14) and r.hi90_abs == pytest.approx(hi, abs=1e-14)
        assert r.lo90_pct == pytest.approx(100 * lo / ls[r.base].mean(), abs=1e-10)            # база процента — Q_b, не Q W9
        assert r.lo99_abs <= r.lo95_abs <= r.lo90_abs <= r.hi90_abs <= r.hi95_abs <= r.hi99_abs


# ---------- два семейства: Холм внутри 8 строк и N программы из ключа (№ 103) ----------

def test_holm8_known_answer_and_pN_1098_two_columns(hand):
    m = hand[2]
    p = m["p_dm"].to_numpy(float)
    assert np.allclose(m["p_holm8"], holm(p), atol=1e-15, rtol=0)
    assert np.array_equal(m["p_N"].to_numpy(float), np.minimum(1.0, 1098 * p))
    assert (m["n_holm"] == 1098).all()
    assert m["family_a"].iloc[0] == "Холм внутри 8 строк пилота RG" and "n = 1098" in m["family_b"].iloc[0] and "S.RG.registered" in m["family_b"].iloc[0]
    assert (m["p_holm8"] >= p - 1e-18).all() and not np.array_equal(m["p_holm8"].to_numpy(float), m["p_N"].to_numpy(float))


def test_holm8_known_hand_vector_not_by_rows_seven_or_N():
    """Ручной вектор p (8 значений): Холм-8 = [0,008·…]: p_(1)=0,001 → 8·0,001; шаги с монотонностью. Ответ посчитан рукой."""
    p = np.array([0.001, 0.004, 0.009, 0.02, 0.2, 0.3, 0.9, 0.01])
    want = np.array([0.008, 0.028, 0.054, 0.08, 0.6, 0.6, 0.9, 0.054])            # сорт.: .001→8·.001; .004→7·.004=.028; .009→6·.009=.054; .01→5·.01=.05→max(.054)=.054; .02→4·.02=.08; .2→3·.2=.6; .3→2·.3=.6; .9→.9
    assert np.allclose(holm(p), want, atol=1e-15)
    assert np.allclose(S.holm_n(p, 8), want, atol=1e-15)
    with pytest.raises(ValueError):                                              # Холм по 7 при 8 конечных p — отказ библиотеки
        S.holm_n(p, 7)
    assert not np.allclose(S.holm_n(p, 1098), want)


def _stat_rows(monkeypatch, ps):
    """Подмена p DM восьми строк известным вектором (бутстрап и SPA — настоящие): знак и ответ Холма от заданных p."""
    from models_v2.s18 import w15_eval as WE
    real, it = WE.row, iter(ps)

    def row(*a, **k):
        o = real(*a, **k)
        p = next(it)
        o["p_dm"], o["p_adj"] = p, (float(S.holm_n([p], a[8])[0]) if k.get("spa") else min(1.0, a[8] * p))
        return o
    monkeypatch.setattr(WE, "row", row)


def test_main_rows_holm8_and_pN_on_known_p_vector(monkeypatch):
    ls, tp = hand_ls()
    pv = [0.001, 0.004, 0.009, 0.02, 0.2, 0.3, 0.9, 0.01]
    _stat_rows(monkeypatch, pv)
    m = T.main_rows(ls, tp, 1098)
    assert np.allclose(m["p_holm8"], [0.008, 0.028, 0.054, 0.08, 0.6, 0.6, 0.9, 0.054], atol=1e-15)
    assert np.allclose(m["p_N"], np.minimum(1, 1098 * np.array(pv)), atol=1e-15)
    assert np.allclose(m["p_N"].iloc[:2], [1.0, 1.0])


@pytest.mark.parametrize("old,new,label", [("S.holm_n(p, len(p))", "S.holm_n(p, N)", "Холм по N вместо 8"), ("S.holm_n(p, len(p))", "S.holm_n(p, 7)", "Холм по 7"),
                                           ("S.holm_n(p, len(p))", "S.holm_n(p, 1)", "Холм по 1")])
def test_mutants_holm_is_not_8_are_caught(monkeypatch, old, new, label):
    mt = mutant("drg_eval_t", old, new, tag=label)
    ls, tp = hand_ls()
    _stat_rows(monkeypatch, [0.001, 0.004, 0.009, 0.02, 0.2, 0.3, 0.9, 0.01])
    try:
        got = mt.main_rows(ls, tp, 1098)["p_holm8"]
    except ValueError:
        return                                                                       # библиотека отказала: N Холма < числа p
    assert not np.allclose(got, [0.008, 0.028, 0.054, 0.08, 0.6, 0.6, 0.9, 0.054], atol=1e-12), label


def test_mutant_pN_by_rows_is_caught_by_internal_check_and_known_answer(hand):
    """N = числу строк (8) вместо N ключа: p_N = min(1, 8·p) ≠ min(1, 1098·p). Внутренняя сверка main_rows сама отказывает при расхождении."""
    ls, tp, m = hand
    mt = mutant("drg_eval_t", 'E.row("RG", blk, "пилот RG, " + plc, hid, h, b, ls, tp, N, spa=(blk == "6а"))', 'E.row("RG", blk, "пилот RG, " + plc, hid, h, b, ls, tp, len(ROWS), spa=(blk == "6а"))')
    with pytest.raises(SystemExit):
        mt.main_rows(ls, tp, 1098)


# ---------- вердикт R1 (№ 125, 158) ----------

@pytest.mark.parametrize("delta,p_dm,p_n,p_spa,alpha,start", [
    (0.5, 1e-9, 1e-9, 1e-9, 0.05, "переключение пользы не показало"), (0.0, 1e-9, 1e-9, 1e-9, 0.05, "переключение пользы не показало"),
    (-1.0, 0.07, 0.5, 0.5, 0.05, "численно лучше постоянной DRe, номинально не значимо"), (-1.0, 0.07, 0.5, 0.5, 0.10, "номинально значимо, после поправки на поиск (N 1098) не значимо"),
    (-1.0, 0.01, 0.5, 0.01, 0.05, "номинально значимо, после поправки на поиск (N 1098) не значимо"), (-1.0, 0.01, 0.01, 0.5, 0.05, "номинально значимо, после поправки на поиск (N 1098) не значимо"),
    (-1.0, 0.00001, 0.01, 0.01, 0.05, "значимо и после поправки на поиск (N 1098)"), (-1.0, 0.00001, 0.05, 0.01, 0.05, "номинально значимо"), (-1.0, 0.05, 0.9, 0.9, 0.05, "численно лучше")])
def test_verdict_r1_grid_known_answers(delta, p_dm, p_n, p_spa, alpha, start):
    v = T.verdict_r1(delta, p_dm, p_n, p_spa, alpha, 1098)
    assert v.startswith(start) and v.endswith("; " + T.PHRASE) and "подтвержд" not in v.replace(T.PHRASE, "").lower()


def test_verdict_r1_levels_only_in_row_one_and_phrase_always(hand):
    m = hand[2]
    for c in ("verdict_rg", "verdict_rg_10", "verdict_rg_01"):
        assert m[c].iloc[0].endswith(T.PHRASE) and (m[c].iloc[1:] == "").all()


@pytest.mark.parametrize("old,new", [("if not delta < 0:", "if not delta > 0:"), ("if not delta < 0:", "if not delta <= 0:"), ("elif not p_dm < alpha:", "elif not p_dm <= alpha:"),
                                     ("elif not (p_n < alpha and p_spa < alpha):", "elif not (p_n < alpha or p_spa < alpha):"), ("elif not (p_n < alpha and p_spa < alpha):", "elif not p_n < alpha:"),
                                     ("return \"%s; %s\" % (v, PHRASE)", "return v")])
def test_verdict_mutants_are_caught(old, new):
    mt = mutant("drg_eval_t", old, new)
    grid = [(0.5, 1e-9, 1e-9, 1e-9), (0.0, 1e-9, 1e-9, 1e-9), (-1.0, 0.07, 0.5, 0.5), (-1.0, 0.05, 0.9, 0.9), (-1.0, 0.01, 0.5, 0.01), (-1.0, 0.01, 0.01, 0.5), (-1.0, 0.00001, 0.01, 0.01)]
    assert any(mt.verdict_r1(*g, 0.05, 1098) != T.verdict_r1(*g, 0.05, 1098) for g in grid)


def test_mutant_reversed_row_sign_of_delta_caught(hand):
    ls, tp, m = hand
    mt = mutant("drg_eval_t", '("H-RG:DRe", RGE, DRE, "6а", "главная")', '("H-RG:DRe", DRE, RGE, "6а", "главная")')
    r = mt.main_rows(ls, tp, 1098).iloc[0]
    assert r["delta_pct"] > 0 and m.iloc[0]["delta_pct"] < 0 and r["delta_pct"] != pytest.approx(m.iloc[0]["delta_pct"], abs=1e-6)


# ---------- bound_rows ----------

@pytest.fixture(scope="module")
def bound():
    w = tw()
    return w, T.bound_rows(w["ls"], w["F"], w["tp"], 1098)


def _A(ls, j, b):
    return 100.0 * (ls[W9].mean() - ls[j].mean()) / ls[b].mean()


def test_bound_known_answers_A_b_and_exact_dre(bound):
    """A_b = 100·(Q_W9 − Q_ряда)/Q_b (знаменатель Q_b, не Q_W9); у DRe Q построено так, что A_K3 = 4,45 п.п. ровно (мир `tw`)."""
    (w, b) = bound
    ls = w["ls"]
    e, d = b.set_index("series").loc[E], b.set_index("series").loc[DRE]
    assert d["A_K3"] == pytest.approx(4.45, abs=1e-9)
    for r, j in ((e, E), (d, DRE)):
        assert r["A_K2"] == pytest.approx(_A(ls, j, "K2"), abs=1e-10) and r["A_K3"] == pytest.approx(_A(ls, j, "K3"), abs=1e-10)
        assert r["A_min"] == pytest.approx(min(_A(ls, j, "K2"), _A(ls, j, "K3")), abs=1e-10)
        assert r["binding"] == ("K2" if _A(ls, j, "K2") < _A(ls, j, "K3") else "K3")
    assert d["A_K3"] != pytest.approx(100.0 * (ls[W9].mean() - ls[DRE].mean()) / ls[W9].mean(), abs=1e-3)


def test_bound_asw_known_answer_straight_from_losses_and_not_rounded_difference(bound):
    (w, b) = bound
    ls, e = w["ls"], b.set_index("series").loc[E]
    for k in ("K2", "K3"):
        direct = 100.0 * (ls[DRE].mean() - ls[E].mean()) / ls[k].mean()
        assert e["Asw_%s" % k] == pytest.approx(direct, abs=1e-10)
        rounded = round(_A(ls, E, k), 2) - round(_A(ls, DRE, k), 2)
        assert abs(direct - rounded) > 1e-4 and abs(e["Asw_%s" % k] - rounded) > 1e-4         # мир выбран так, что округление различимо
        assert e["Asw_%s_lo90" % k] <= e["Asw_%s_hi90" % k] and np.isfinite(e["Asw_%s_lo90" % k])
    d = b.set_index("series").loc[DRE]
    assert np.isnan(d["Asw_K2"]) and np.isnan(d["Asw_K3"])


def test_bound_asw_interval_equals_independent_bootstrap_and_2197(bound):
    (w, b) = bound
    ls, tp = w["ls"], w["tp"]
    e = b.set_index("series").loc[E]
    idx = S.idx_for(len(tp))
    bm = {k: ls[k][idx].mean(axis=1) for k in (DRE, E, "K3")}
    lo, hi = np.percentile(100.0 * (bm[DRE] - bm[E]) / bm["K3"], [5, 95])
    assert e["Asw_K3_lo90"] == pytest.approx(lo, abs=1e-10) and e["Asw_K3_hi90"] == pytest.approx(hi, abs=1e-10)
    keep = np.asarray(tp != pd.Timestamp("2022-02-24"))
    assert keep.sum() == 2197
    assert e["Asw_K3_2197"] == pytest.approx(100.0 * (ls[DRE][keep].mean() - ls[E][keep].mean()) / ls["K3"][keep].mean(), abs=1e-10) and e["Asw_K3_2197"] != pytest.approx(e["Asw_K3"], abs=1e-9)


def test_bound_N_from_argument_enters_search_boundary(bound):
    (w, b) = bound
    e = b.set_index("series").loc[E]
    assert e["N"] == 1098 and e["n_holm"] == 1098
    assert e["c_N"] == pytest.approx(NormalDist().inv_cdf(1 - 0.10 / (2 * 1098)), abs=1e-12)
    assert e["LN_min"] <= e["L_min"] <= e["A_min"] and all(c in b.columns for c in ("st_point_3", "st_sim_4", "st_search_5", "A_K2_lo90_2197"))
    assert e["note_asw"].startswith("A^sw_b = 100·(Q_DRe − Q_RGe)/Q_b") and "caution" in b.columns


@pytest.mark.parametrize("old,new", [("pt = 100.0 * (sub[DRE].mean() - sub[RGE].mean()) / sub[b].mean() if sw else np.nan", "pt = 100.0 * (sub[DRE].mean() - sub[RGE].mean()) / sub[W9].mean() if sw else np.nan"),
                                     ("pt = 100.0 * (sub[DRE].mean() - sub[RGE].mean()) / sub[b].mean() if sw else np.nan",
                                      "pt = (round(100.0 * (sub[W9].mean() - sub[RGE].mean()) / sub[b].mean(), 2) - round(100.0 * (sub[W9].mean() - sub[DRE].mean()) / sub[b].mean(), 2)) if sw else np.nan"),
                                     ("pt = 100.0 * (sub[DRE].mean() - sub[RGE].mean()) / sub[b].mean() if sw else np.nan", "pt = 100.0 * (sub[RGE].mean() - sub[DRE].mean()) / sub[b].mean() if sw else np.nan"),
                                     ("E.bound_rows(\"RG\", dict(ls=ls, tp=tp, N=N, main=m, F=F))", "E.bound_rows(\"RG\", dict(ls=ls, tp=tp, N=len(ROWS), main=m, F=F))")])
def test_bound_mutants_are_caught(bound, old, new):
    (w, b) = bound
    mt = mutant("drg_eval_t", old, new)
    mb = mt.bound_rows(w["ls"], w["F"], w["tp"], 1098).set_index("series").loc[E]
    e = b.set_index("series").loc[E]
    assert abs(mb["Asw_K3"] - e["Asw_K3"]) > 1e-6 or abs(mb["c_N"] - e["c_N"]) > 1e-6 or abs(mb["LN_min"] - e["LN_min"]) > 1e-6


# ---------- regime: «режим × знак», Σ вкладов = Δ ----------

def _own_cells(w):
    ls, F, lab, n = w["ls"], w["F"], w["lab"], len(w["rv"])
    a, act = w["a"], w["act"]
    absa = 100 * np.abs(np.exp(a) - 1)
    top = act & (absa > np.quantile(absa[act], 0.8))
    cls = np.full(n, "неактивно (a = 0)", object)
    cls[(a > 0) & top], cls[(a > 0) & ~top] = T.SIGNS[0], T.SIGNS[1]
    cls[(a < 0) & top], cls[(a < 0) & ~top] = T.SIGNS[2], T.SIGNS[3]
    return cls


@pytest.fixture(scope="module")
def reg():
    w = small_world()
    return w, T.regime(w["ls"], w["F"], w["lab"], w["rv"], w["tp"])


def test_regime_known_answer_each_cell_and_identities(reg):
    w, df = reg
    ls, lab, n = w["ls"], w["lab"], len(w["rv"])
    cls = _own_cells(w)
    qw, qe = ls[W9].mean(), ls[DRE].mean()
    cells = df[(df.regime != T.ALL) & (df.sign_class != T.ALL)]
    assert len(cells) == 25 and sum(cells["n"]) == n
    for r in cells.itertuples():
        m = (lab == r.regime) & (cls == r.sign_class)
        assert r.n == m.sum()
        assert r.c_dre_pp_w9 == pytest.approx(100 * (ls[DRE] - ls[W9])[m].sum() / (n * qw), abs=1e-12)
        assert r.c_rge_pp_w9 == pytest.approx(100 * (ls[E] - ls[W9])[m].sum() / (n * qw), abs=1e-12)
        assert r.c_sw_pp_dre == pytest.approx(100 * (ls[E] - ls[DRE])[m].sum() / (n * qe), abs=1e-12)
        assert r.qc_rge == pytest.approx(ls[E][m].sum() / n, abs=1e-14)
        assert r.n_rge_eq_dre == int((w["F"][E] == w["F"][DRE])[m].sum()) and r.n_active_dre == int((w["F"][DRE] != w["F"][W9])[m].sum())
    for k, want in (("c_dre_pp_w9", 100 * (qe / qw - 1)), ("c_rge_pp_w9", 100 * (ls[E].mean() / qw - 1)), ("c_sw_pp_dre", 100 * (ls[E].mean() / qe - 1))):
        assert cells[k].sum() == pytest.approx(want, abs=1e-12)                                    # Σ клеток = Δ %
    assert cells["qc_rge"].sum() == pytest.approx(ls[E].mean(), abs=1e-13)                         # Σ = Q ряда
    out = cells[cells.regime != "RV_d верх"]
    assert (out["c_rge_pp_w9"].abs() < 1e-12).all()                                              # вне «верх» RG-e = W9
    top = cells[cells.regime == "RV_d верх"]
    assert np.allclose(top["c_rge_pp_w9"], top["c_dre_pp_w9"], atol=1e-12)


def test_regime_sign_classes_use_dre_sign_and_all_active_quintile(reg):
    w, df = reg
    cls = _own_cells(w)
    assert sum(1 for c in T.SIGNS if (cls == c).any()) == 5
    sub = df[(df.regime != T.ALL) & (df.sign_class != T.ALL)].groupby("sign_class")["n"].sum()
    for c in T.SIGNS:
        assert sub[c] == (cls == c).sum()


def test_regime_refusals_bad_label_dropped_date_and_inconsistent_loss(reg):
    w, _ = reg
    bad = w["lab"].copy()
    bad[3] = "что-то"
    with pytest.raises(SystemExit):
        T.regime(w["ls"], w["F"], bad, w["rv"], w["tp"])
    with pytest.raises(SystemExit):
        T.regime(w["ls"], w["F"], w["lab"][:-1], w["rv"], w["tp"])
    ls2 = dict(w["ls"], **{E: w["ls"][E] * (1 + 1e-9)})
    with pytest.raises(SystemExit):
        T.regime(ls2, w["F"], w["lab"], w["rv"], w["tp"])


@pytest.mark.parametrize("old,new,label", [("fe, f0 = np.asarray(F[DRE], float), np.asarray(F[W9], float)", "fe, f0 = np.asarray(F[RGE], float), np.asarray(F[W9], float)", "знак по RG-e"),
                                           ("np.quantile(absa[act], 0.8)", "np.quantile(absa[sg > 0], 0.8)", "квинтиль по повышениям"),
                                           ("cells = [_cell(ls, F, (lab == g) & (cls == s), g, s) for g in REGIMES for s in SIGNS]", "cells = [_cell(ls, F, (lab == g) & (cls == s), g, s) for g in REGIMES for s in SIGNS[:4]]", "выброшен класс (даты)"),
                                           ("want_c = s[\"c_dre_pp_w9\"] if g == \"RV_d верх\" else s[\"c_dre_pp_w9\"] * 0.0", "want_c = s[\"c_dre_pp_w9\"]", "тождество вне верх снято")])
def test_regime_mutants_are_caught(reg, old, new, label):
    w, df = reg
    mt = mutant("drg_eval_t", old, new, tag=label)
    try:
        d2 = mt.regime(w["ls"], w["F"], w["lab"], w["rv"], w["tp"])
    except SystemExit:
        return                                                                                  # тождества сами отказали
    a, b = df.sort_values(["regime", "sign_class"]).reset_index(drop=True), d2.sort_values(["regime", "sign_class"]).reset_index(drop=True)
    assert not (len(a) == len(b) and np.array_equal(a["n"], b["n"]) and np.allclose(a["c_dre_pp_w9"], b["c_dre_pp_w9"], atol=1e-12)), label


def test_regime_mutant_dropped_class_breaks_sum_of_cells():
    """Выброшенная дата (класс клеток не покрывает все даты) ломает Σ клеток — отказ тождеств (а не тихая таблица)."""
    w = small_world()
    mt = mutant("drg_eval_t", "cells = [_cell(ls, F, (lab == g) & (cls == s), g, s) for g in REGIMES for s in SIGNS]", "cells = [_cell(ls, F, (lab == g) & (cls == s), g, s) for g in REGIMES for s in SIGNS[:4]]")
    with pytest.raises(SystemExit):
        mt.regime(w["ls"], w["F"], w["lab"], w["rv"], w["tp"])


# ---------- years ----------

@pytest.fixture(scope="module")
def yrs():
    w = tw()
    return w, T.years(w["ls"], w["F"], w["tp"])


def test_years_sum_of_period_contributions_equals_delta_all_bases(yrs):
    w, y = yrs
    ls = w["ls"]
    for b in (W9, DRE, "K1", "K2", "K3"):
        full = 100 * (ls[E].mean() / ls[b].mean() - 1)
        for kind in ("period", "half"):
            s = y[(y.base == b) & (y.series == E) & (y.item == "period") & (y.note == kind) & y.contrib_pct.notna()]
            assert len(s) >= 2 and abs(s["contrib_pct"].sum() - full) < 1e-9, (b, kind)
    per = y[(y.base == W9) & (y.item == "period") & (y.note == "period") & y.contrib_pct.notna()]
    assert len(per) >= 10 and abs(per["contrib_pct"].sum() - 100 * (ls[E].mean() / ls[W9].mean() - 1)) < 1e-9


def test_years_day_2022_02_24_known_answer(yrs):
    w, y = yrs
    ls, tp = w["ls"], w["tp"]
    day = np.asarray(tp == pd.Timestamp("2022-02-24"))
    assert day.sum() == 1
    for b in (W9, DRE, "K1", "K2", "K3"):
        r = y[(y.base == b) & (y.item == "day_2022-02-24")].iloc[0]
        c = (ls[E] - ls[b])[day].sum() / len(tp)
        assert r.value == pytest.approx(c, abs=1e-14) and r.contrib_pct == pytest.approx(100 * c / ls[b].mean(), abs=1e-10)
        nd = y[(y.base == b) & (y.item == "no_day")].iloc[0]
        assert nd.n == 2197 and nd.delta_pct == pytest.approx(100 * (ls[E][~day].mean() / ls[b][~day].mean() - 1), abs=1e-10)


def _top_world():
    """Мир: 22 лучших для RG-e даты (потеря RG-e ниже потери базы) и 22 худших (выше) — худшие по |g| крупнее лучших; тогда «22 худших» и «по |g|» дают иной срез."""
    w = tw()
    ls = {k: v.copy() for k, v in w["ls"].items()}
    n = len(ls[E])
    rng = np.random.default_rng(SEED + 3)
    pos = rng.choice(np.arange(5, n - 5), 44, replace=False)
    best, worst = pos[:22], pos[22:]
    for b in (W9, DRE):
        ls[E][best] = ls[b][best] - rng.uniform(0.2, 0.3, 22)
        ls[E][worst] = ls[b][worst] + rng.uniform(0.5, 0.9, 22)
    ls[E][ls[E] <= 0.0] = 1e-3
    return w, ls, best, worst


def test_years_ci_rows_drop_22_best_for_rge_known_answer_not_worst_not_abs():
    w, ls, best, worst = _top_world()
    F = w["F"]
    y = T.years(ls, F, w["tp"])
    n = len(w["tp"])
    for b in (DRE, W9):
        g = ls[b] - ls[E]
        order = np.argsort(-g, kind="stable")[:22]
        keep = np.ones(n, bool)
        keep[order] = False
        r = y[(y.base == b) & (y.item == "ci_no_top22")].iloc[0]
        assert r.n == n - 22 and r.key == str(n - 22)
        assert r.delta_pct == pytest.approx(100 * (ls[E][keep].mean() / ls[b][keep].mean() - 1), abs=1e-10)
        for bad in (np.argsort(g, kind="stable")[:22], np.argsort(-np.abs(g), kind="stable")[:22]):
            k2 = np.ones(n, bool)
            k2[bad] = False
            assert abs(r.delta_pct - 100 * (ls[E][k2].mean() / ls[b][k2].mean() - 1)) > 1e-6
        a = y[(y.base == b) & (y.item == "ci_all")].iloc[0]
        assert a.delta_pct == pytest.approx(100 * (ls[E].mean() / ls[b].mean() - 1), abs=1e-10) and a.n == n
        d = y[(y.base == b) & (y.item == "ci_no_day")].iloc[0]
        day = np.asarray(w["tp"] == pd.Timestamp("2022-02-24"))
        assert d.n == 2197 and d.delta_pct == pytest.approx(100 * (ls[E][~day].mean() / ls[b][~day].mean() - 1), abs=1e-10)
        assert r.lo90_pct <= r.hi90_pct and np.isfinite(r.p_dm)
        assert r.active_w9 == int((F[E] != F[W9])[keep].sum()) and r.active_dre == int((F[E] != F[DRE])[keep].sum())


@pytest.mark.parametrize("old,new,label", [("np.argsort(-(lb - lh), kind=\"stable\")[:H.TOPK]", "np.argsort((lb - lh), kind=\"stable\")[:H.TOPK]", "22 худших"),
                                           ("np.argsort(-(lb - lh), kind=\"stable\")[:H.TOPK]", "np.argsort(-np.abs(lb - lh), kind=\"stable\")[:H.TOPK]", "по |g|"),
                                           ("(\"ci_no_day\", \"2022-02-24\", ~day, \"без 24.02.2022\")", "(\"ci_no_day\", \"2022-02-24\", np.ones(n, bool), \"без 24.02.2022\")", "24.02.2022 не выброшен")])
def test_years_mutants_are_caught(old, new, label):
    w, ls, best, worst = _top_world()
    mt = mutant("drg_eval_t", old, new, tag=label)
    a, b = T.years(ls, w["F"], w["tp"]), mt.years(ls, w["F"], w["tp"])
    key = ["base", "item"]
    ca = a[a.item.str.startswith("ci_")].set_index(key)["delta_pct"]
    cb = b[b.item.str.startswith("ci_")].set_index(key)["delta_pct"]
    assert not np.allclose(ca.to_numpy(float), cb.reindex(ca.index).to_numpy(float), atol=1e-9, equal_nan=True), label


# ---------- ties ----------

def test_ties_known_answers():
    w = tw()
    t = T.ties(w["ls"], w["F"])
    q = t[t.item == "qlike"].set_index("series")["value"]
    assert all(q[k] == pytest.approx(w["ls"][k].mean(), abs=1e-14) for k in T.SERIES)
    nd = t[t.item == "n_differ"].set_index(["series", "base"])["value"]
    F = w["F"]
    assert nd[(E, W9)] == int((F[E] != F[W9]).sum()) and nd[(E, DRE)] == int((F[E] != F[DRE]).sum()) and nd[(T.RGS, W9)] == int((F[T.RGS] != F[W9]).sum())
    assert 0 < nd[(E, DRE)] and nd[(E, W9)] == int(w["top"].sum())                                 # RG-e ≠ W9 ровно на «верх» (F DRe ≠ F W9 в мире)
