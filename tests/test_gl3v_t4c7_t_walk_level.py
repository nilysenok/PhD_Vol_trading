"""Тестировщик C7, лист T: оператор S и свойство уровня на применённом множителе; подача кадров GBMp. Мутанты карточек: h1 № 7, 8, 15; h5 № 13, 14, 17; h22 № 9, 10 (+ № 194, 195, 205).
Ожидаемый ln A считается независимо (numpy, по пулу T бумаги), а не модулем `s_op`."""
from __future__ import annotations

import functools

import numpy as np
import pytest

import t4c7_e_synth as H
import test_gl3v_t4c7_t_mut as MU
from models_v2.gl3v.t4c7 import gbm as GB
from models_v2.gl3v.t4c7 import s_op as S
from models_v2.gl3v.t4c7 import walk as W

VAR = W.Variant("lin", "lin")


@functools.lru_cache(maxsize=None)
def case(h):
    rows, _ = H.panel(nt=3, n=520, h=h, w=0.6, th=(0.35,), seed=9)
    D = H.last_month_starts(rows)[0]
    return rows, D, H.month_days(rows, D), W.RSpec(embargo=h)


def expected_ln_a(rows, D, days, spec):
    """ln A независимо: S по бумаге — обрезка по min/max h на T бумаги и вычитание ln mean_T e^h; плюс mean_T A по бумаге."""
    P = W.closed(rows.tp, D)
    sel = W._choose(rows, P, VAR, spec, None)
    assert sel.point is not None
    rP, rD = rows.take(P), rows.take(days)
    hT, hD = sel.des.h(sel.par, rP), sel.des.h(sel.par, rD)
    out, lev = np.empty(len(days)), []
    for u in np.unique(rD.tk):
        a = hT[rP.tk == u]
        lme = a.max() + np.log(np.mean(np.exp(a - a.max())))
        out[rD.tk == u] = np.clip(hD[rD.tk == u], a.min(), a.max()) - lme
        lev.append(abs(np.exp(np.clip(a, a.min(), a.max()) - lme).mean() - 1.0))
    return out, max(lev)


def applied_multiplier_is_s(h):
    rows, D, days, spec = case(h)
    exp, lev = expected_ln_a(rows, D, days, spec)
    got, snap = W.fit_month(rows, D, days, VAR, spec)
    assert np.abs(exp).max() > 0.05 and lev <= 1e-12                         # поправка живая, mean_T A = 1 по каждой бумаге
    assert np.allclose(got, exp, rtol=1e-11, atol=1e-12) and snap.level_dev <= 1e-12


def pooled_fit_s(hT, tkT):
    sb = S.fit_s(hT, np.zeros(len(hT), int))
    u = np.unique(tkT)
    return S.SBounds({k: sb.lo[0] for k in u}, {k: sb.hi[0] for k in u}, {k: sb.lme[0] for k in u})


@pytest.mark.parametrize("h", [1, 5, 22])
def test_t08_s_per_ticker_on_T_not_pooled_not_removed_not_by_R_h1_n7_h5_n13_h22_n9(h):
    """Мутанты: S по пулу бумаг; S снят (ln A = h); границы обрезки и нормировка по строкам прогноза R, а не по T."""
    ck = lambda: applied_multiplier_is_s(h)  # noqa: E731
    MU.caught(ck, (S, "fit_s", pooled_fit_s))
    MU.caught(ck, (W, "_ln_a", ("S.apply_s(sb, _h(des, par, rR, tR), rR.tk)", "_h(des, par, rR, tR)")))
    MU.caught(ck, (S, "apply_s", ("np.clip(h[k], sb.lo[u], sb.hi[u]) - sb.lme[u]", "np.clip(h[k], h[k].min(), h[k].max()) - lme(h[k])")))
    MU.caught(ck, (S, "apply_s", ("- sb.lme[u]", "")))                      # нормировка снята только на прогнозных строках и на T
    tr = ("sb = S.fit_s(hT, rT.tk)", "sb = S.fit_s(np.concatenate([hT, _h(des, par, rR, tR)]), np.concatenate([rT.tk, rR.tk]))")
    MU.caught(ck, (W, "_ln_a", tr))                                         # границы и нормировка по T ∪ R (прогнозные строки в статистике уровня)


def gate_sees_broken_application(h):
    rows, D, days, spec = case(h)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(S, "apply_s", MU.mutate(S.apply_s, ("- sb.lme[u]", "")))     # строка применения сломана
        MU.must_raise(RuntimeError, lambda: W.fit_month(rows, D, days, VAR, spec))


@pytest.mark.parametrize("h", [1, 5, 22])
def test_t09_level_gate_is_on_applied_multiplier_h1_n8_h5_n14_h22_n10(h):
    """Класс № 205: ворота «mean_T A = 1» стоят на применённом множителе. Мутанты: ворота сняты; ворота считают уровень отдельной формулой, не `apply_s`."""
    ck = lambda: gate_sees_broken_application(h)  # noqa: E731
    MU.caught(ck, (W, "fit_month", ("lev = S.level_dev(sb, hT, rP.tk)", "lev = 0.0")))
    MU.caught(ck, (S, "level_dev", ("a = np.exp(apply_s(sb, hT, tkT))", "a = np.exp(np.asarray(hT, float) - np.array([sb.lme[u] for u in tkT]))")))


@functools.lru_cache(maxsize=None)
def gbm_case():
    rows, _ = H.panel(nt=4, n=1100, h=1, w=0.6, th=(0.35,), amp=0.35, shape=60.0, extra_x=2, seed=1)
    perm = np.random.default_rng(0).permutation(len(rows.y))
    junk = H.mod(rows, np.ones(len(rows.y), bool), ell=lambda e: e[perm], X=lambda x: x[perm])
    D = H.last_month_starts(rows)[0]
    return rows, junk, D, H.month_days(rows, D)


def gbmp_feeding():
    rows, junk, D, days = gbm_case()
    var, seen = W.Variant("gbm", "gbm"), []
    orig_fit, orig_h = GB.GbmDesign.fit, GB.GbmDesign.h

    def fit(self, r, point, lin, rows_tree=None):
        seen.append(("fit", rows_tree is not None))
        return orig_fit(self, r, point, lin, rows_tree)

    def hh(self, gp, r, rows_tree=None):
        seen.append(("h", rows_tree is not None))
        return orig_h(self, gp, r, rows_tree)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(GB.GbmDesign, "fit", fit)
        mp.setattr(GB.GbmDesign, "h", hh)
        a1, s1 = W.fit_month(rows, D, days, var, tree=rows)                    # вход деревьев = кадр: деревья выбраны, подача видна
    a0, s0 = W.fit_month(rows, D, days, var)
    assert seen and all(flag for _, flag in seen), "деревья получили не входы GBMp (tree=None)"
    assert np.abs(s0.params["theta"]).max() > 0 and s1.params["trees"] > 0 and np.array_equal(a0, a1)
    aj, sj = W.fit_month(rows, D, days, var, tree=junk)                        # сдвинутый вход: LIN-часть прежняя, деревья читают поданное
    assert s0.params["theta"] == sj.params["theta"] and s0.params["w"] == sj.params["w"]
    assert not np.array_equal(a0, aj)


def test_t10_gbmp_trees_get_shifted_rows_lin_part_unshifted_h1_n15():
    """Мутанты: LIN-часть GBMp читает сдвинутый кадр; деревья в обучении (b_i / выбор / итог) или в прогнозе видят несдвинутый вход."""
    MU.caught(gbmp_feeding, (W, "_choose", ("rP = rows.take(P)", "rP = (rows if tree is None else tree).take(P)")))
    MU.caught(gbmp_feeding, (W, "_choose", ("gbm.fit(rP, n, lpar, _sub(tree, P))", "gbm.fit(rP, n, lpar, None)")))
    MU.caught(gbmp_feeding, (W, "_select_trees", ("_sub(tree, T), _sub(tree, Vb)", "None, None")))
    MU.caught(gbmp_feeding, (W, "fit_month", ("_sub(tree, days)", "None")))
