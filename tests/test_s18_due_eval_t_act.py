"""UE, Т-В, `due_eval_t.act` и `z1_link` (STAT_PLAN разд. 7): срабатывания, удачные / ложные / ничьи (по разности потерь, не по знаку F), G⁺ − L⁻ = Q_RG − Q (1e-12), выходы выше обоих
(max(W9, DRe), оба), Σ (l_x − l_k)/n = Q_x − Q_k, 22 даты Ж-306 только объяснение, связь с z1. Известный ответ на 12 датах — числа выписаны вручную в комментариях. Мутанты."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import mutant  # noqa: E402
from models_v2.s18 import due_eval_t as T  # noqa: E402

CAUGHT = (AssertionError, SystemExit, KeyError, ValueError)
UX, UC, UK, RG, DRE, W9 = T.UX, T.UC, T.UK, T.RGE, T.DRE, T.W9


def world12(bad=None):
    """12 дат. RG: l = 0,1…1,2, F = 1. UE-x: срабатывания на 1…5: l − 0,1 (удачн.), −0,3 (удачн.), +0,2 (ложн.), +0,05 (ложн.), ±0 (ничья); F_x всегда ВЫШЕ F_RG (знак F не различает).
    W9: F = 1,12, DRe: 1,0 (на 5 — 1,18). Выход выше обоих — F_x > max: даты 2 (1,2 > 1,12), 3 (1,3 > 1,12); на 5 F_x = 1,15 < 1,18 — не выход (только W9 его бы засчитал).
    UE-k = min(UE-x, max): 2 → l_k = l_x + 0,1; 3 → l_k = l_x − 0,05. UE-c: F ≠ RG на 0…7, l = l_RG − 0,01 (8 удачных)."""
    rg = np.arange(1, 13) / 10.0
    dx = np.zeros(12)
    dx[1:6] = [-0.1, -0.3, 0.2, 0.05, 0.0]
    dk = np.zeros(12)
    dk[2], dk[3] = 0.1, -0.05
    dc = np.where(np.arange(12) < 8, -0.01, 0.0)
    ls = {RG: rg, UX: rg + dx, UK: rg + dx + dk, UC: rg + dc, DRE: rg * 1.1, W9: rg * 1.2, "K1": rg * 1.3, "K2": rg * 1.4, "K3": rg * 1.5}
    fx = np.ones(12)
    fx[1:6] = [1.1, 1.2, 1.3, 1.1, 1.15]
    w9, dre = np.full(12, 1.12), np.ones(12)
    dre[5] = 1.18
    cmax = np.maximum(w9, dre)
    fk = np.where(fx > 1.0, np.minimum(fx, cmax), 1.0)
    fc = np.where(np.arange(12) < 8, 1.05, 1.0)
    F = {RG: np.ones(12), UX: fx, UK: fk, UC: fc, DRE: dre, W9: w9}
    if bad == "dropped_x":                      # потеря UE-x ≠ RG на дате, где F_x = F_RG (срабатывание «выброшено»)
        ls[UX] = ls[UX].copy()
        ls[UX][9] += 0.1
    if bad == "dropped_c":                      # потеря UE-c ≠ RG там, где F_c = F_RG (на выходы выше обоих не влияет)
        ls[UC] = ls[UC].copy()
        ls[UC][9] -= 0.1
    if bad == "dropped_k":                     # потеря UE-k ≠ UE-x вне выходов выше обоих
        ls[UK] = ls[UK].copy()
        ls[UK][1] += 0.1
    tp = pd.bdate_range("2022-02-14", periods=12)
    x = np.array([0.0, 0.2, 0.5, 0.0, np.nan, 0.1, 0, 0, 0, 0, 0, 0.3])
    lab = np.array(["верх", "не верх", "верх", "не верх", "верх", "прочее", "нет RV_d", "верх", "верх", "не верх", "не верх", "верх"], object)
    return ls, F, {"x": x}, lab, tp, tp[[1, 2, 3, 8]]


def get(df, item, series, key):
    r = df[(df["item"] == item) & (df["series"] == series) & (df["key"] == key)]
    assert len(r) == 1, (item, series, key)
    return r.iloc[0]


def check(df):
    v = lambda i, s, k: float(get(df, i, s, k)["value"])
    q = lambda s: v("qlike", s, "")
    assert q(RG) == pytest.approx(0.65, abs=1e-12) and q(UX) == pytest.approx(0.65 + (-0.1 - 0.3 + 0.2 + 0.05) / 12, abs=1e-12)
    for s, nd in ((UX, 5), (UC, 8), (UK, 5)):
        assert v("trigger", s, "F≠RG") == nd
    assert (v("n_differ", UX, RG), v("n_differ", UC, RG), v("n_differ", UK, RG), v("n_differ", UX, UK)) == (5, 8, 5, 2)
    # UE-x: удачных 2, ложных 2, ничья 1; G⁺ = 0,4/12, L⁻ = 0,25/12; разность = Q_RG − Q_x = 0,15/12
    assert (v("good_false", UX, "n_good"), v("good_false", UX, "n_false"), v("good_false", UX, "n_tie")) == (2, 2, 1)
    assert v("good_false", UX, "G+") == pytest.approx(0.4 / 12, abs=1e-14) and v("good_false", UX, "L-") == pytest.approx(0.25 / 12, abs=1e-14)
    assert v("good_false", UX, "G+ - L-") == pytest.approx(q(RG) - q(UX), abs=1e-12) == pytest.approx(0.15 / 12, abs=1e-12)
    assert get(df, "good_false", UX, "G+")["pp"] == pytest.approx(100 * (0.4 / 12) / 0.65, abs=1e-10)          # п.п. Q_RG
    assert (v("good_false", UC, "n_good"), v("good_false", UC, "n_false"), v("good_false", UC, "n_tie")) == (8, 0, 0)
    assert v("good_false", UK, "G+ - L-") == pytest.approx(q(RG) - q(UK), abs=1e-12)
    # выходы выше обоих: даты 2, 3; Σ (l_x − l_k)/n = (−0,1 + 0,05)/12 = Q_x − Q_k
    assert v("exceed", UX, "n") == 2 and (v("exceed", UX, "n_good"), v("exceed", UX, "n_false")) == (1, 1)
    assert v("exceed", UX, "sum_vs_UEk") == pytest.approx(-0.05 / 12, abs=1e-14) == pytest.approx(q(UX) - q(UK), abs=1e-12)
    assert v("exceed", UX, "sum_vs_RG") == pytest.approx((-0.3 + 0.2) / 12, abs=1e-14)
    assert v("exceed", UX, "gain_good") == pytest.approx(0.1 / 12, abs=1e-14) and v("exceed", UX, "loss_false") == pytest.approx(0.05 / 12, abs=1e-14)
    # 22 даты (здесь 4: 1, 2, 3, 8): срабатываний 3; Σ (l_x − l_RG)/n = (−0,1 − 0,3 + 0,2)/12; доля в Q_RG − Q_x = 0,2/0,15
    assert v("or22", UX, "n_dates") == 4 and v("or22", UX, "n_trig") == 3
    assert v("or22", UX, "sum_l_UE_minus_l_RG") == pytest.approx(-0.2 / 12, abs=1e-14)
    assert v("or22", UX, "share_of_Q_RG_minus_Q_UE") == pytest.approx(0.2 / 0.15, abs=1e-10)
    assert "только для объяснения" in get(df, "or22", UX, "n_dates")["note"]
    assert v("signal", "x", "x>0") == 4 and "конечных x: 11" in get(df, "signal", "x", "x>0")["note"]
    for k, (nl, nt) in {"верх": (6, 2), "не верх": (4, 2), "прочие": (2, 1)}.items():                 # метки 0…11 вручную; срабатывания 1…5: не верх, верх, не верх, верх, прочее
        r = get(df, "trigger_lab", UX, k)
        assert (r["n"], r["value"]) == (nl, nt), (k, r["n"], r["value"])


def test_known_answer_12_dates():
    ls, F, src, lab, tp, od = world12()
    check(T.act(ls, F, src, lab, tp, od))


@pytest.mark.parametrize("bad", ["dropped_x", "dropped_c", "dropped_k"])
def test_dropped_date_breaks_identity(bad):
    ls, F, src, lab, tp, od = world12(bad)
    with pytest.raises(SystemExit):
        T.act(ls, F, src, lab, tp, od)


def test_or_date_not_in_calendar_refused():
    ls, F, src, lab, tp, _ = world12()
    with pytest.raises(SystemExit):
        T.act(ls, F, src, lab, tp, pd.DatetimeIndex(["2022-02-15", "2030-01-01"]))


MUT = [
    ("удачное по знаку F, не по потерям", [("good, bad, tie = t & (dl > 0), t & (dl < 0), t & (dl == 0)", "good, bad, tie = t & (np.asarray(F[s]) > np.asarray(F[RGE])), t & (np.asarray(F[s]) < np.asarray(F[RGE])), t & (np.asarray(F[s]) == np.asarray(F[RGE]))")]),
    ("ничья засчитана удачной", [("good, bad, tie = t & (dl > 0), t & (dl < 0), t & (dl == 0)", "good, bad, tie = t & (dl >= 0), t & (dl < 0), t & (dl == 0)")]),
    ("выход выше только W9", [("exc = np.asarray(F[UX]) > np.maximum(np.asarray(F[W9]), np.asarray(F[DRE]))", "exc = np.asarray(F[UX]) > np.asarray(F[W9])")]),
    ("выход выше max → min", [("exc = np.asarray(F[UX]) > np.maximum(np.asarray(F[W9]), np.asarray(F[DRE]))", "exc = np.asarray(F[UX]) > np.minimum(np.asarray(F[W9]), np.asarray(F[DRE]))")]),
    ("знак разности потерь (L⁻ вместо G⁺)", [("lr, dl = ls[RGE], ls[RGE] - ls[s]", "lr, dl = ls[RGE], ls[s] - ls[RGE]")]),
    ("22 даты: дополнение", [("m =np.asarray(tp.isin(pd.DatetimeIndex(or_days)))", "m = ~np.asarray(tp.isin(pd.DatetimeIndex(or_days)))")]),
    ("доля 22 дат со знаком", [("-d_or / gap if abs(gap) > TOL_ID else NAN", "d_or / gap if abs(gap) > TOL_ID else NAN")]),
    ("вклад 22 дат без деления на n", [("d_or = float(((ls[UX] - ls[RGE])[m]).sum()) / n", "d_or = float(((ls[UX] - ls[RGE])[m]).sum())")]),
]


@pytest.mark.parametrize("name,pairs", MUT, ids=[m[0] for m in MUT])
def test_act_mutants_caught(name, pairs):
    mt = mutant("due_eval_t", pairs, tag=name)
    ls, F, src, lab, tp, od = world12()
    with pytest.raises(CAUGHT):
        check(mt.act(ls, F, src, lab, tp, od))


@pytest.mark.parametrize("name,pairs,bad", [("тождество G⁺ − L⁻ снято", [("if abs(gp - lm - gap) > TOL_ID:", "if False:")], "dropped_c"),
                                            ("тождество выходов снято", [("if abs(s_k - gap) > TOL_ID:", "if False:")], "dropped_k")])
def test_identity_mutants_survive_corruption_real_code_refuses(name, pairs, bad):
    """Мутант «тождество снято» проходит честные данные; ловит его порча: настоящий код отказывает, мутант — нет (тест test_dropped_date_breaks_identity падает на мутанте)."""
    ls, F, src, lab, tp, od = world12(bad)
    with pytest.raises(SystemExit):
        T.act(ls, F, src, lab, tp, od)
    ls, F, src, lab, tp, od = world12(bad)
    mt = mutant("due_eval_t", pairs, tag=name)
    mt.act(ls, F, src, lab, tp, od)                                                                  # мутант не отказал → порча его выявляет


def test_z1_link_known_answer_and_mutant():
    x = np.array([0, .5, 0, 1.0, .2, 0, .7, np.nan])
    z = np.array([-1, .3, .1, 2, -.5, np.nan, .4, 1.0])
    ok = np.isfinite(x) & np.isfinite(z)
    a, zz = x[ok], z[ok]
    df = T.z1_link(x, z)
    v = lambda k: float(get(df, "z1_link", "x", k)["value"])
    assert v("pearson x~z1") == pytest.approx(np.corrcoef(a, zz)[0, 1], abs=1e-12)
    assert v("spearman x~z1") == pytest.approx(pd.Series(a).corr(pd.Series(zz), method="spearman"), abs=1e-12)
    assert v("pearson x~max(0,z1)") == pytest.approx(np.corrcoef(a, np.maximum(0, zz))[0, 1], abs=1e-12)
    assert v("share x>0 | z1>0") == pytest.approx(0.75) and v("share z1>0 | x>0") == pytest.approx(0.75)
    assert get(df, "z1_link", "x", "pearson x~z1")["n"] == 6 and not math.isnan(v("pearson x~z1"))
    mt = mutant("due_eval_t", [("ok = np.isfinite(x) & np.isfinite(z1)", "ok = np.isfinite(x)")], tag="z1ok")
    with pytest.raises(CAUGHT):
        assert not math.isnan(float(get(mt.z1_link(x, z), "z1_link", "x", "pearson x~z1")["value"]))
