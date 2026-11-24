"""AB, Т-В, `dab_eval_t.act / mult / bound_rows / coef` (STAT_PLAN разд. 6, 7): известный ответ своими формулами на синтетике (повышения/понижения, полезные/ошибочные/ничьи по РАЗНОСТИ ПОТЕРЬ, G⁺, L⁻, тождество,
разложение, средний множитель на I = 1 / I = 0, A^ab из потерь, 2197 дат, помесячные оценки и итоги), отказ при изменении вне S; мутанты. Seeds мира 49900…; реальных данных нет."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_dab_eval_helpers import CAUGHT, HAT, N_AB, ctx, mutant, tol  # noqa: E402
from s18_dab_helpers import guard  # noqa: E402,F401
from _pytest.outcomes import Failed  # noqa: E402
from models_v2.s18 import dab_eval_t as T  # noqa: E402
from models_v2.s18 import w15_eval as E  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
AB = T.AB


@pytest.fixture(autouse=True)
def _tol():
    with tol():
        yield


def one(a, **kw):
    return T.UT._one(a, **kw)


def chk_act(mod, c, ls=None):
    ls = ls or c["ls"]
    F, top, S, tp, n = c["F"], c["top"], c["S"], c["tp"], c["n"]
    a = mod.act(ls, F, top, S, tp)
    q = {k: float(ls[k].mean()) for k in ls}
    for k in T.SERIES:
        assert one(a, item="qlike", series=k)["value"] == pytest.approx(q[k], abs=1e-15)
    for h, b in ((T.XJ, T.RGE), (T.XA, T.RGE), (T.XB, T.RGE), (T.XC, T.RGE), (T.XJ, T.XA), (T.XJ, T.XB)):
        assert one(a, item="n_differ", series=h, key=b)["value"] == int((F[h] != F[b]).sum())
    assert one(a, item="rows_S", series="S")["value"] == int(S.sum())
    for s in AB:
        dl, ch = ls[T.RGE] - ls[s], F[s] != F[T.RGE]
        up, dn = F[s] > F[T.RGE], F[s] < F[T.RGE]
        for gn, gm in (("все даты", np.ones(n, bool)), ("I = 1", top), ("I = 0", ~top)):
            for kn, km in (("повышения", up), ("понижения", dn), ("все изменения", ch)):
                m, k = gm & km, gn + ", " + kn + ": "
                good, bad, tie = m & (dl > 0), m & (dl < 0), m & (dl == 0)                      # знак — по разности потерь, не по знаку изменения F
                assert one(a, item="good_false", series=s, key=k + "n_changes")["value"] == m.sum()
                assert one(a, item="good_false", series=s, key=k + "n_good")["value"] == good.sum()
                assert one(a, item="good_false", series=s, key=k + "n_false")["value"] == bad.sum()
                assert one(a, item="good_false", series=s, key=k + "n_tie")["value"] == tie.sum()
                G, Lm = dl[good].sum() / n, -dl[bad].sum() / n
                assert one(a, item="good_false", series=s, key=k + "G+")["value"] == pytest.approx(G, abs=1e-15)
                assert one(a, item="good_false", series=s, key=k + "L-")["value"] == pytest.approx(Lm, abs=1e-15)
                assert one(a, item="good_false", series=s, key=k + "G+")["pp"] == pytest.approx(100 * G / q[T.RGE], abs=1e-12)
                if gn == "все даты" and kn == "все изменения":
                    assert G - Lm == pytest.approx(q[T.RGE] - q[s], abs=1e-12)                  # тождество G⁺ − L⁻ = Q_RG − Q
        assert one(a, item="good_false", series=s, key="Q_RG - Q_s")["value"] == pytest.approx(q[T.RGE] - q[s], abs=1e-15)
    dc = {o.key: o.value for o in a[a["item"] == "decomp"].itertuples()}
    assert dc["Q_RG - Q_ABj"] == pytest.approx(q[T.RGE] - q[T.XJ], abs=1e-15) and dc["Q_RG - Q_ABa"] == pytest.approx(q[T.RGE] - q[T.XA], abs=1e-15)
    assert dc["Q_RG - Q_ABb"] == pytest.approx(q[T.RGE] - q[T.XB], abs=1e-15)
    assert dc["interaction"] == pytest.approx(q[T.XA] + q[T.XB] - q[T.RGE] - q[T.XJ], abs=1e-15)    # взаимодействие


@pytest.mark.parametrize("kind", ["base", "strong"])
def test_act_known_answer(kind):
    chk_act(T, ctx(kind))


def test_act_up_down_present_and_good_false_both_signs():
    c = ctx("base")
    a = T.act(c["ls"], c["F"], c["top"], c["S"], c["tp"])
    for s in AB[:3]:
        assert one(a, item="good_false", series=s, key="все даты, повышения: n_changes")["value"] > 0
        assert one(a, item="good_false", series=s, key="все даты, понижения: n_changes")["value"] > 0
        assert one(a, item="good_false", series=s, key="все даты, все изменения: n_good")["value"] > 0
        assert one(a, item="good_false", series=s, key="все даты, все изменения: n_false")["value"] > 0


def tie_ls(c):
    """Потери ряда AB-j равны потерям RG-e на 5 датах изменения (F ≠), ряд тот же: ничья — не полезное и не ошибочное."""
    ls = {k: v.copy() for k, v in c["ls"].items()}
    ix = np.flatnonzero(c["F"]["AB-j"] != c["F"]["RG-e"])[:5]
    ls["AB-j"][ix] = ls["RG-e"][ix]
    return ls, ix


def test_tie_is_neither_good_nor_false():
    c = ctx("base")
    ls, ix = tie_ls(c)
    chk_act(T, c, ls)
    a = T.act(ls, c["F"], c["top"], c["S"], c["tp"])
    assert one(a, item="good_false", series="AB-j", key="все даты, все изменения: n_tie")["value"] >= 5
    good = one(a, item="good_false", series="AB-j", key="все даты, все изменения: n_good")["value"]
    a0 = T.act(c["ls"], c["F"], c["top"], c["S"], c["tp"])
    assert good <= one(a0, item="good_false", series="AB-j", key="все даты, все изменения: n_good")["value"]


def test_change_outside_S_is_refused():
    c = ctx("base")
    with pytest.raises(SystemExit, match="вне S"):
        T.act(c["ls"], c["F"], c["top"], np.zeros(c["n"], bool), c["tp"])


def test_decomp_interaction_matches_losses():
    c = ctx("strong")
    a = T.act(c["ls"], c["F"], c["top"], c["S"], c["tp"])
    q = {k: float(v.mean()) for k, v in c["ls"].items()}
    got = one(a, item="decomp", series="AB-j", key="interaction")["value"]
    assert got == pytest.approx(q["AB-a"] + q["AB-b"] - q["RG-e"] - q["AB-j"], abs=1e-15)
    assert abs(got) > 1e-6                                                                       # не вырождено в 0: тест различает знак


ACT_MUT = [
    ("ничья засчитана полезной", [("good, bad, tie = m & (dl > 0), m & (dl < 0), m & (dl == 0)", "good, bad, tie = m & (dl >= 0), m & (dl < 0), m & (dl == 0)")], "tie"),
    ("ничья засчитана ошибочной", [("good, bad, tie = m & (dl > 0), m & (dl < 0), m & (dl == 0)", "good, bad, tie = m & (dl > 0), m & (dl <= 0), m & (dl == 0)")], "tie"),
    ("полезное по знаку изменения F, а не потерь", [("good, bad, tie = m & (dl > 0), m & (dl < 0), m & (dl == 0)", "good, bad, tie = m & (F[s] < F[RGE]), m & (F[s] > F[RGE]), m & (dl == 0)")], "base"),
    ("повышения и понижения перепутаны", [('KINDS = (("повышения", 1), ("понижения", -1), ("все изменения", 0))', 'KINDS = (("повышения", -1), ("понижения", 1), ("все изменения", 0))')], "base"),
    ("группы I = 1 / I = 0 перепутаны", [('GROUPS = (("все даты", None), ("I = 1", True), ("I = 0", False))', 'GROUPS = (("все даты", None), ("I = 1", False), ("I = 0", True))')], "base"),
    ("G⁺ без деления на n", [("gp, lm = float(dl[good].sum()) / n, float(-dl[bad].sum()) / n", "gp, lm = float(dl[good].sum()), float(-dl[bad].sum()) / n")], "base"),
    ("выбывшая дата: потеря даты обнулена", [("    dl = ls[RGE] - ls[s]  ", "    dl = (ls[RGE] - ls[s]) * (np.arange(len(ls[s])) != 305)  ")], "base"),
    ("проверка «вне S» снята", [("        if out.any():", "        if False:")], "outS"),
    ("взаимодействие с обратным знаком", [("    inter = float(ls[XA].mean() + ls[XB].mean() - qr - ls[XJ].mean())", "    inter = -float(ls[XA].mean() + ls[XB].mean() - qr - ls[XJ].mean())")], "base"),
    ("тождество G⁺ − L⁻ не проверяется и L⁻ со знаком", [("float(-dl[bad].sum()) / n", "float(dl[bad].sum()) / n"), ("            if gname == \"все даты\" and sign == 0 and abs(gp - lm - gap) > TOL_ID:", "            if False:")], "base"),
]


@pytest.mark.parametrize("name,pairs,mode", ACT_MUT, ids=[m[0] for m in ACT_MUT])
def test_act_mutants_caught(name, pairs, mode):
    mt = mutant("dab_eval_t", pairs, tag=name)
    with pytest.raises(CAUGHT + (Failed,)):
        if mode == "outS":
            c = ctx("base")
            with pytest.raises(SystemExit, match="вне S"):
                mt.act(c["ls"], c["F"], c["top"], np.zeros(c["n"], bool), c["tp"])
        elif mode == "tie":
            c = ctx("base")
            chk_act(mt, c, tie_ls(c)[0])
        else:
            for kind in ("base", "strong"):
                chk_act(mt, ctx(kind))


def chk_mult(mod, c):
    F, top, S = c["F"], c["top"], c["S"]
    mu = mod.mult(F, top, S)
    for s in (T.XJ, T.XA, T.XB, T.XC, T.RGE):
        for gn, grp in (("I = 1", True), ("I = 0", False)):
            m = S & (top == grp)
            f, r, w = F[s][m], F[T.RGE][m], F[T.W9][m]
            assert one(mu, series=s, key=gn + ": среднее F/RG")["value"] == pytest.approx((f / r).mean(), abs=1e-15)
            assert one(mu, series=s, key=gn + ": среднее ln(F/RG)")["value"] == pytest.approx(np.log(f / r).mean(), abs=1e-15)
            assert one(mu, series=s, key=gn + ": среднее F/W9")["value"] == pytest.approx((f / w).mean(), abs=1e-15)
            assert one(mu, series=s, key=gn + ": среднее F/RG")["n"] == m.sum()
    m1, m0 = S & top, S & ~top
    assert one(mu, series=T.RGE, key="I = 1: среднее F/W9")["value"] == pytest.approx((F[T.DRE][m1] / F[T.W9][m1]).mean(), abs=1e-15)   # у RG-e на I = 1 — множитель DRe/W9
    assert one(mu, series=T.RGE, key="I = 0: среднее F/RG")["value"] == pytest.approx(1.0, abs=1e-15)
    assert one(mu, series=T.RGE, key="I = 0: среднее F/W9")["value"] == pytest.approx(1.0, abs=1e-15)
    assert abs(one(mu, series=T.XJ, key="I = 1: среднее F/RG")["value"] - 1.0) > 1e-4 and m0.any()


def test_mult_known_answer_both_groups():
    for kind in ("base", "strong"):
        chk_mult(T, ctx(kind))


MULT_MUT = [
    ("множитель по всем датам, а не по S", [("m = S_ & (top == grp)", "m = (top == grp)")]),
    ("множитель по всем датам S без деления на I", [("m = S_ & (top == grp)", "m = S_")]),
    ("I = 1 и I = 0 перепутаны", [("m = S_ & (top == grp)", "m = S_ & (top != grp)")]),
    ("знаменатель W9 заменён на RG", [("f, r, w = (np.asarray(F[k], float)[m] for k in (s, RGE, W9))", "f, r, w = (np.asarray(F[k], float)[m] for k in (s, RGE, RGE))")]),
    ("ln без логарифма", [('("ln(F/RG)", np.log(f / r))', '("ln(F/RG)", f / r)')]),
    ("отношение наоборот", [('("F/RG", f / r)', '("F/RG", r / f)')]),
]


@pytest.mark.parametrize("name,pairs", MULT_MUT, ids=[m[0] for m in MULT_MUT])
def test_mult_mutants_caught(name, pairs):
    mt = mutant("dab_eval_t", pairs, tag=name)
    with pytest.raises(CAUGHT):
        for kind in ("base", "strong"):
            chk_mult(mt, ctx(kind))


def chk_bound(mod, c):
    ls, F, tp = c["ls"], c["F"], c["tp"]
    b = mod.bound_rows(ls, F, tp, N_AB)
    assert list(b["series"]) == ["AB-j", "AB-a", "AB-b", "AB-c", "RG-e"]
    q = {k: float(v.mean()) for k, v in ls.items()}
    keep = np.asarray(tp != E.DAY)
    assert keep.sum() == c["n"] - 1
    for o in b.itertuples():
        ref = E.bound_rows("AB", dict(ls=ls, tp=tp, N=N_AB, main=o.series, F=F))
        for col in ("A_K2", "A_K3", "A_min", "L_min", "LN_min", "A_min_2197"):
            assert getattr(o, col) == pytest.approx(ref[col], rel=1e-12, abs=1e-12), col         # A_b — над W9, N = 1105
        for k in ("K2", "K3"):
            assert getattr(o, "A_" + k) == pytest.approx(100 * (q[k] - q[o.series]) / q[k] - 100 * (q[k] - q[T.W9]) / q[k], abs=1e-9)
        if o.series == T.RGE:
            assert np.isnan(o.Aab_K2) and np.isnan(o.Aab_K3)
            continue
        for k in ("K2", "K3"):
            assert getattr(o, "Aab_" + k) == pytest.approx(100 * (q[T.RGE] - q[o.series]) / q[k], abs=1e-9)        # из потерь, не разность округлённых A
            sub = lambda x: ls[x][keep].mean()                                                                       # noqa: E731
            assert getattr(o, "Aab_%s_2197" % k) == pytest.approx(100 * (sub(T.RGE) - sub(o.series)) / sub(k), abs=1e-9)
            assert getattr(o, "Aab_%s_lo90" % k) <= getattr(o, "Aab_" + k) + 1e-9 and getattr(o, "Aab_%s_hi90" % k) >= getattr(o, "Aab_" + k) - 1e-9
        assert o.to3_pp == pytest.approx(3.0 - o.A_min, abs=1e-12) and o.to3_pp_2197 == pytest.approx(3.0 - o.A_min_2197, abs=1e-12)
    assert abs(b.iloc[0]["Aab_K2"] - b.iloc[0]["Aab_K2_2197"]) > 1e-9                           # 24.02.2022 действительно влияет: 2197 ≠ 2198


def test_bound_known_answer():
    for kind in ("base", "strong"):
        chk_bound(T, ctx(kind))


A_LOOP = "    for m in (XJ, XA, XB, XC, RGE):\n        o = E.bound_rows(\"AB\", dict(ls=ls, tp=tp, N=N, main=m, F=F))"
BOUND_MUT = [
    ("24.02.2022 не выброшен в 2197", [("    keep = np.asarray(tp != E.DAY)\n    for m in", "    keep = np.ones(len(tp), bool)\n    for m in")]),
    ("A^ab как разность округлённых A", [('        o["to3_pp"], o["to3_pp_2197"]', '        o["Aab_K2"] = round(o["A_K2"], 2) - round(0.0, 2)\n        o["to3_pp"], o["to3_pp_2197"]')]),
    ("до +3 с обратным знаком", [('o["to3_pp"], o["to3_pp_2197"] = GOAL_PP - o["A_min"], GOAL_PP - o["A_min_2197"]', 'o["to3_pp"], o["to3_pp_2197"] = o["A_min"] - GOAL_PP, o["A_min_2197"] - GOAL_PP')]),
    ("RG-e выброшен из строк", [("    for m in (XJ, XA, XB, XC, RGE):\n        o = E.bound_rows", "    for m in (XJ, XA, XB, XC):\n        o = E.bound_rows")]),
    ("N = числу строк (12) в границе", [(A_LOOP, "    for m in (XJ, XA, XB, XC, RGE):\n        o = E.bound_rows(\"AB\", dict(ls=ls, tp=tp, N=12, main=m, F=F))")]),
    ("A^ab со знаменателем Q_W9 вместо Q_b", [("UT._ue_cols(ls, k, m, suf)", "UT._ue_cols(dict(ls, K2=ls[W9], K3=ls[W9]), k, m, suf)")]),
    ("A^ab от Q_RG − Q_ряда наоборот", [('o.update({c.replace("Aue_", "Aab_"): v for c, v in UT._ue_cols(ls, k, m, suf).items()})', 'o.update({c.replace("Aue_", "Aab_"): (-v if c.startswith("Aue_K") and "lo90" not in c and "hi90" not in c else v) for c, v in UT._ue_cols(ls, k, m, suf).items()})')]),
]


@pytest.mark.parametrize("name,pairs", BOUND_MUT, ids=[m[0] for m in BOUND_MUT])
def test_bound_mutants_caught(name, pairs):
    mt = mutant("dab_eval_t", pairs, tag=name)
    with pytest.raises(CAUGHT):
        for kind in ("base", "strong"):
            chk_bound(mt, ctx(kind))


def test_coef_known_answer_and_summary():
    c = ctx("base")
    cf = c["coef"]
    for s in AB:
        mo = cf[(cf["kind"] == "month") & (cf["series"] == s)]
        assert len(mo) == 6 and (mo["n_rows"] == 50).all()                                        # только активные месяцы
        for col in "abc":
            assert list(mo[col + "_hat"]) == [float(x) for x in HAT[s][col]]
    mj = cf[(cf["kind"] == "month") & (cf["series"] == "AB-j")]
    assert list(mj["on_bound"]) == [False, False, False, True, True, False]                        # a = 1 и b = −1 — на пределе
    sm = lambda s, st, col: T._sm(cf, s, st, col)                                                   # noqa: E731
    a = np.array(HAT["AB-j"]["a"])
    assert sm("AB-j", "mean", "a_hat") == pytest.approx(a.mean(), abs=1e-15) and sm("AB-j", "median", "a_hat") == pytest.approx(np.median(a), abs=1e-15)
    assert sm("AB-j", "share_pos", "a_hat") == pytest.approx(3 / 6) and sm("AB-j", "share_neg", "a_hat") == pytest.approx(2 / 6) and sm("AB-j", "share_zero", "a_hat") == pytest.approx(1 / 6)
    assert sm("AB-j", "share_zero", "b_hat") == pytest.approx(1 / 6) and sm("AB-j", "share_bound", "a_hat") == pytest.approx(2 / 6)
    assert sm("AB-a", "mean", "a_hat") == pytest.approx(a.mean()) and "b_hat" not in cf[(cf["kind"] == "summary") & (cf["series"] == "AB-a")].dropna(axis=1, how="all").columns
    assert sm("AB-c", "share_bound", "c_hat") == 0.0 and sm("AB-b", "share_bound", "b_hat") == pytest.approx(1 / 6)
    assert cf[cf["kind"] == "month"]["refit"].nunique() == 6


def chk_coef(mod, c):
    cf = mod.coef({i: c["L"]["fr"][i].reset_index(drop=True) for i in AB})
    mj = cf[(cf["kind"] == "month") & (cf["series"] == "AB-j")]
    assert len(mj) == 6 and list(mj["a_hat"]) == [float(x) for x in HAT["AB-j"]["a"]] and list(mj["on_bound"]) == [False, False, False, True, True, False]
    sm = lambda s, st, col: float(T.UT._one(cf, kind="summary", series=s, stat=st)[col])         # noqa: E731
    a = np.array(HAT["AB-j"]["a"])
    assert sm("AB-j", "median", "a_hat") == pytest.approx(np.median(a)) and sm("AB-j", "share_pos", "a_hat") == pytest.approx(0.5) and sm("AB-j", "share_zero", "a_hat") == pytest.approx(1 / 6)
    assert sm("AB-j", "share_neg", "a_hat") == pytest.approx(2 / 6) and sm("AB-j", "share_bound", "a_hat") == pytest.approx(2 / 6)
    mb = cf[(cf["kind"] == "month") & (cf["series"] == "AB-b")]
    assert len(mb) == 6 and list(mb["b_hat"]) == [float(x) for x in HAT["AB-b"]["b"]]
    ma = cf[(cf["kind"] == "month") & (cf["series"] == "AB-a")]
    assert list(ma["on_bound"]) == [False, False, False, True, False, False] and sm("AB-a", "mean", "a_hat") == pytest.approx(a.mean())     # AB-a: предел по a, а не по b
    assert sm("AB-a", "share_bound", "a_hat") == pytest.approx(1 / 6)


COEF_MUT = [
    ("предел: строгое > вместо ≥", [("abs(float(r[c + \"_hat\"])) >= LIM[c] - 1e-9", "abs(float(r[c + \"_hat\"])) > LIM[c]")]),
    ("медиана заменена средним", [('("median", lambda v: v.median())', '("median", lambda v: v.mean())')]),
    ("доля > 0 нестрогая", [('("share_pos", lambda v: (v > 0).mean())', '("share_pos", lambda v: (v >= 0).mean())')]),
    ("доля = 0 как ≤ 0", [('("share_zero", lambda v: (v == 0).mean())', '("share_zero", lambda v: (v <= 0).mean())')]),
    ("неактивные месяцы в оценках", [('for D, g in f[f["active"].to_numpy(bool)].groupby("refit", sort=True):', 'for D, g in f.groupby("refit", sort=True):')]),
    ("AB-a использует b", [('USED = {XJ: ("a", "b"), XA: ("a",), XB: ("b",), XC: ("c",)}', 'USED = {XJ: ("a", "b"), XA: ("b",), XB: ("b",), XC: ("c",)}')]),
    ("граница a = 1 заменена 2", [("LIM = dict(a=1.0, b=1.0, c=0.5)", "LIM = dict(a=2.0, b=1.0, c=0.5)")]),
]


@pytest.mark.parametrize("name,pairs", COEF_MUT, ids=[m[0] for m in COEF_MUT])
def test_coef_mutants_caught(name, pairs):
    chk_coef(T, ctx("base"))
    mt = mutant("dab_eval_t", pairs, tag=name)
    with pytest.raises(CAUGHT):
        chk_coef(mt, ctx("base"))
