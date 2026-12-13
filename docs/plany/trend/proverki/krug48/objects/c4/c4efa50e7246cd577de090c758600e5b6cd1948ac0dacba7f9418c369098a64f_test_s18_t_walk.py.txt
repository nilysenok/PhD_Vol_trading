"""S-T-WALK (Ж-262), тестировщик: проход `t_walk` на синтетике — правило R, включение, нулевой сигнал, PIT (W.G2 на синтетике), база пары = выпущенный θ_R(d_j) (класс № 179), заморозка θ_R (W.G3). Честные детекторы пусты."""
import torch  # noqa: I001

import numpy as np
import pandas as pd
import pytest
import ast
from pathlib import Path

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import t_model as TM
from models_v2.s18 import t_walk as TW
from models_v2.s18 import t_walk_chk as K
import test_s18_t_model_h as H
import test_s18_t_walk_h as WH


def base_problems(wrap=None) -> list:
    """V, переданный в обучение месяца, несёт 𝓜_R, η_p каждой пары из θ_R **её** строки d_j, а не θ месяца D; база G — rck.F_fr (ctx.lnf0)."""
    ctx, D0, th = WH.ctx_syn(950, 6)
    mr_true, ep_true = H.released_parts(D0, th)
    a, b = WH.month_at(ctx, "2021-03-01")
    seen, bad = [], []

    def spy(V, form, lam, c, m, *args, **k):
        seen.append((np.asarray(V.sel), V.mr.numpy().copy(), V.ep.numpy().copy()))
        return [np.zeros(TM.NP[form])]
    fm = TW.fit_month if wrap is None else wrap(TW.fit_month, ctx, D0, th, a)
    with WH.patched(TM, fit=spy), WH.patched(TW, fit_month=fm):
        TW.walk_variant("rckt", ctx, positions={a})
    old = np.flatnonzero(th[:a].any(axis=1))
    sens = int((np.abs(H.released_parts(D0, np.tile(th[a], (len(th), 1)))[0][old] - mr_true[old]) > 1e-9).sum())
    bad += ["нет чувствительности: θ_R месяца D даёт те же 𝓜_R на прошлых парах (%d)" % sens] * (sens < 20 or len(seen) == 0)
    for sel, mr, ep in seen:
        bad += ["V.mr/ep пар не из выпущенного θ_R(d_j) (%d пар)" % int((np.abs(mr - mr_true[sel]) > 1e-12).sum())] * bool((np.abs(mr - mr_true[sel]) > 1e-12).any() or (np.abs(ep - ep_true[sel]) > 1e-12).any())
    lnf = np.log(ctx.rck["F_fr"].to_numpy(float))
    bad += ["ctx.lnf0 ≠ ln rck.F_fr"] * (not np.array_equal(ctx.lnf0, lnf))
    return bad


def frozen_calls(path: Path) -> list:
    return [n.lineno for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, (ast.Name, ast.Attribute)) and getattr(n, "attr", getattr(n, "id", "")) in ("fit_r", "loss_r")]


def frozen_problems(fit_month=None) -> list:
    """Проход не вызывает `r_loss.fit_r` / `loss_r` (θ_R не переобучается, W.G3): подмена на «бомбу», месяц с реальным обучением δ; θ в результате — только δ (NP[form])."""
    ctx, _, _ = WH.ctx_syn(950, 7, dl=(0.3, 0.2), sig=0.2, jump=0.0)
    a, b = WH.month_at(ctx, "2021-03-01")
    boom = lambda *x, **k: (_ for _ in ()).throw(AssertionError("переобучение θ_R: r_loss.fit_r / loss_r"))
    fm = fit_month or TW.fit_month
    try:
        with WH.patched(RL, fit_r=boom, loss_r=boom):
            r = fm(ctx, "T", RL.pool_of("CK", ctx.D, ctx.x, a), np.arange(a, b), ctx.rck["C"].to_numpy(float)[a:b])
    except AssertionError as e:
        return [str(e)]
    return ["theta длины %d вместо %d" % (len(r["theta"]), TM.NP["T"])] * (len(r["theta"]) != TM.NP["T"]) + ["месяц не активен"] * (not r["active"])


def test_honest_detectors_are_clean():
    assert WH.spy_problems() == [] and WH.rule_problems() == [] and WH.zero_problems() == [] and WH.incl_problems() == []
    assert base_problems() == [] and frozen_problems() == []


def test_constants_follow_spec_protocol():
    assert TW.LAMS == RL.GRID == (1e-1, 1e-2, 1e-3) and TW.MIN_POOL == RW.MIN_POOL == 630 and RW.NB == 3 and RW.VAL == 126 and RW.MIN_W == 2
    assert set(TW.IDS) == set(TW.OUTS) == set(TM.SRC) and TW.IDS["rckt"] == "S-RCKT" and TW.IDS["rcdt"] == "S-RCDT"


def test_blocks_train_never_contains_validation_and_blocks_are_last_126_each():
    P = np.arange(900)
    bl = RW.blocks(P)
    assert [len(V) for _, V in bl] == [126] * 3 and bl[-1][1][-1] == 899
    for T, V in bl:
        assert T.max() < V.min() and len(set(T) & set(V)) == 0


def test_pit_real_training_corruption_does_not_change_month():
    assert WH.pit_problems("rckt") == []


@pytest.mark.parametrize("var", ["rckt0", "rcdt"])
def test_pit_other_forms(var):
    assert WH.pit_problems(var, seeds=(0,)) == []


def test_pit_detector_is_sensitive_corrupting_pool_pairs_does_change_result():
    """Контроль чувствительности: порча RV пары из пула (t⁺ ≤ D) меняет прогноз — иначе PIT-проверка ничего не измеряет."""
    ctx, _, _ = WH.ctx_syn(950, 2, dl=(0.4, 0.3), su_sl=1.0, sig=0.2, jump=0.0)
    a, b = WH.month_at(ctx, "2021-03-01")
    c0, P = ctx.rck["C"].to_numpy(float), RL.pool_of("CK", ctx.D, ctx.x, a)
    r0 = TW.fit_month(ctx, "T", P, ctx.dp[a:b], c0[a:b])
    rv2 = ctx.rv.copy()
    rv2[P[-5:]] *= 3.0
    r1 = TW.fit_month(ctx.with_rv(rv2), "T", P, ctx.dp[a:b], c0[a:b])
    assert not WH.same(r0, r1)


def test_active_month_delta_recovered_on_strong_signal_and_lambda_positive():
    """Сильный заложенный сигнал по z (δ1* = 1,0, граница): месяц активен, λ* > 0, δ̂1 > 0 (знак восстановлен); прогноз C ≠ rck.C."""
    ctx, _, _ = WH.ctx_syn(950, 11, dl=(0.0, 1.0), su_sl=1.0, sig=0.15, jump=0.0)
    a, b = WH.month_at(ctx, "2021-06-01")
    c0 = ctx.rck["C"].to_numpy(float)
    r = TW.fit_month(ctx, "T", RL.pool_of("CK", ctx.D, ctx.x, a), np.arange(a, b), c0[a:b])
    assert r["active"] and r["lam"] > 0 and r["theta"][1] > 0.05 and (r["w"][0] + r["w"][1] + r["w"][2]) > 0
    assert not np.array_equal(r["C"], c0[a:b])
    assert np.isfinite(r["c"]) and r["c"] >= r["m"] > 0


def test_frozen_ast_of_real_modules_is_clean_and_detector_sees_injection(tmp_path):
    assert frozen_calls(Path(TM.__file__)) == [] and frozen_calls(Path(TW.__file__)) == []
    inj = tmp_path / "mut.py"
    inj.write_text(Path(TW.__file__).read_text() + "\n\ndef _mut(V):\n    return RL.fit_r(V, 'CK', 0.1, 1.5, 1.0)\n")
    assert frozen_calls(inj) != [] and K._calls_fit_r(inj) != []


def test_fit_month_refit_of_theta_r_mutation_is_caught_by_bomb():
    """T-M7: θ_R переобучается внутри месяца (`fit_r` над θ_R) — «бомба» frozen_problems срабатывает."""
    orig = TW.fit_month

    def mut(ctx, form, P, days, c0):
        out = orig(ctx, form, P, days, c0)
        V = ctx.view(P)
        RL.fit_r(V, "CK", 1e-2, 1e6, 1.0, "R", seeds=(0,))
        return out
    assert frozen_problems(mut) != []


def test_tdata_theta_free_columns_from_real_frozen_parts_have_no_free_parameters():
    """Обучаемых параметров у T — только δ (2), T0 — 1, DT — 2; в `fit` нет θ_R: число параметров = NP."""
    ctx, _, _ = WH.ctx_syn(400, 3)
    for form in TM.FORMS:
        c, m = RL.clip_stats(ctx.x0, np.arange(300))
        th = TM.fit(ctx.view(np.arange(300)), form, 1e-2, c, m, seeds=(0,))
        assert len(th) == 1 and len(th[0]) == TM.NP[form]
    assert CM.NP == 6 and TM.NP["T"] < CM.NP
    assert pd.DataFrame(np.zeros((1, 6)), columns=list(CM.NAMES["CK"])).shape[1] == 6
