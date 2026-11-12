"""S-T-WALK (Ж-262), тестировщик: обязательные мутации листа T-WALK (спец. разд. 11.6: T-M5, T-M6, T-M7, T-M11, T-M13, T-M15). Каждая подложена на боевой путь `t_walk` через `monkeypatch`/обёртку; детектор обязан быть непустым.
Честная сторона — `test_s18_t_walk.py::test_honest_detectors_are_clean`."""
import torch  # noqa: I001

import numpy as np
import pandas as pd
import pytest

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import t_model as TM
from models_v2.s18 import t_walk as TW
from models_v2.s18 import t_walk_chk as K
import test_s18_t_model_h as H
import test_s18_t_walk as TWT
import test_s18_t_walk_h as WH

ORIG_DECIDE, ORIG_BLOCKS, ORIG_ELL, ORIG_CLIP, ORIG_FIT_MONTH = RW.decide, RW.blocks, RL.ell, RL.clip_stats, TW.fit_month


# ---- T-M5 «закрыто + 1» ---------------------------------------------------------------------------------------------

def test_m5_closed_date_is_d_pool_includes_pair_t_plus_d_plus_1_is_caught(monkeypatch):
    monkeypatch.setattr(YA, "closed_date", lambda tp, d: d)
    assert WH.spy_problems() != [] and WH.pit_problems("rckt", seeds=(0,)) != []


def test_m5_clip_stats_over_all_rows_instead_of_t_b_is_caught_by_pit(monkeypatch):
    monkeypatch.setattr(RL, "clip_stats", lambda x0, T: ORIG_CLIP(x0, np.arange(len(x0))))
    assert WH.pit_problems("rckt", seeds=(0,)) != []


def test_m5_validation_block_with_future_pairs_is_caught_by_pit(monkeypatch):
    """Блок V₃ сдвинут на 5 пар вперёд за пул (в окно t⁺ > D) — порча RV пар t⁺ > D меняет G и λ*."""
    monkeypatch.setattr(RW, "blocks", lambda P, nb=RW.NB: [(T, np.concatenate([V[5:], np.arange(V[-1] + 1, V[-1] + 6)])) for T, V in ORIG_BLOCKS(P, nb)])
    assert WH.pit_problems("rckt", seeds=(0,)) != []


# ---- T-M6 δ = 0 ≠ копия rck.C ----------------------------------------------------------------------------------------

def _recompute_instead_of_copy(ctx, form, P, days, c0):
    out = ORIG_FIT_MONTH(ctx, form, P, days, c0)
    if not out["active"] or out["lam"] == 0.0:
        out["C"] = np.exp(TM.predict_lnc([np.zeros(TM.NP[form])], ctx.view(days), form))      # exp(ln(cfg8·𝓜_R)) вместо копии rck.C
    return out


def test_m6_delta_zero_recomputed_instead_of_copy_is_caught_in_active_month(monkeypatch):
    monkeypatch.setattr(TW, "fit_month", _recompute_instead_of_copy)
    assert WH.zero_problems() != []


def test_m6_inactive_month_recomputed_without_roundtrip_is_caught(monkeypatch):
    def mut(ctx, form, P, days, c0):
        out = ORIG_FIT_MONTH(ctx, form, P, days, c0)
        if not out["active"]:
            out["C"] = ctx.D.c8[days] * ctx.D.mr[days]          # «иной логарифм»: без exp(ln)
        return out
    monkeypatch.setattr(TW, "fit_month", mut)
    assert WH.incl_problems() != []


def test_m6_sensitivity_recompute_differs_from_copy_on_synthetic_rows():
    ctx, _, _ = WH.ctx_syn(400, 4, th=np.zeros((400, 6)))
    rec = np.exp(torch.log(torch.as_tensor(ctx.D.c8 * ctx.D.mr)).numpy())
    assert int((rec != ctx.rck["C"].to_numpy(float)).sum()) >= 5


# ---- T-M7 θ_R переобучается вместо заморозки -----------------------------------------------------------------------

def test_m7_theta_r_refit_by_fit_r_is_caught_by_bomb_and_ast():
    def mut(ctx, form, P, days, c0):
        out = ORIG_FIT_MONTH(ctx, form, P, days, c0)
        RL.loss_r(torch.zeros(6, dtype=torch.float64), ctx.view(P), "CK", 1e-2, 1e6, 1.0)
        return out
    assert TWT.frozen_problems(mut) != []


def test_m7_theta_columns_of_result_are_delta_only_mutation_with_six_theta_is_caught():
    def mut(ctx, form, P, days, c0):
        out = ORIG_FIT_MONTH(ctx, form, P, days, c0)
        out["theta"] = np.zeros(6)
        return out
    assert TWT.frozen_problems(mut) != []


# ---- T-M11 --check пишет файл --------------------------------------------------------------------------------------

def _dir_with_outputs(tmp_path):
    for v in TW.OUTS.values():
        (tmp_path / v).write_bytes(TW.RCK.read_bytes())
    return tmp_path


def test_m11_honest_check_changes_no_output(tmp_path, monkeypatch):
    d = _dir_with_outputs(tmp_path)
    monkeypatch.setattr(TW, "T_DIR", d)
    monkeypatch.setattr(K, "check_file", lambda var, df, x: [])
    h0 = K.tree(d)
    out = K.check()
    assert out == [] and K.tree(d) == h0 and len(h0) == 5


def test_m11_check_that_writes_a_file_is_caught(tmp_path, monkeypatch):
    d = _dir_with_outputs(tmp_path)
    monkeypatch.setattr(TW, "T_DIR", d)
    monkeypatch.setattr(K, "check_file", lambda var, df, x: [(d / "extra.parquet").write_bytes(b"x"), []][1])
    assert any("изменил" in s for s in K.check())


def test_m11_check_that_rewrites_an_output_is_caught(tmp_path, monkeypatch):
    d = _dir_with_outputs(tmp_path)
    monkeypatch.setattr(TW, "T_DIR", d)
    monkeypatch.setattr(K, "check_file", lambda var, df, x: df.assign(rv=df["rv"] * 1.0000001).to_parquet(d / TW.OUTS[var], index=False) or [])
    assert any("изменил" in s for s in K.check())


def test_m11_tree_detects_change_and_new_file(tmp_path):
    (tmp_path / "a.parquet").write_bytes(b"1")
    h = K.tree(tmp_path)
    (tmp_path / "a.parquet").write_bytes(b"2")
    assert K.tree(tmp_path) != h
    (tmp_path / "a.parquet").write_bytes(b"1")
    assert K.tree(tmp_path) == h
    (tmp_path / "b.parquet").write_bytes(b"1")
    assert K.tree(tmp_path) != h


# ---- T-M13 база пары — θ_R текущего месяца вместо выпущенного d_j -----------------------------------------------------

def _current_month_theta(orig, ctx, D0, th, a):
    def mut(c, form, P, days, c0):
        mr, ep = H.released_parts(D0, np.tile(th[a], (len(th), 1)))
        kw = {k: getattr(c.D, k).copy() for k in TM.FIELDS}
        kw["mr"], kw["ep"] = mr, ep
        c.D = TM.TData(**kw)
        return orig(c, form, P, days, c0)
    return mut


def test_m13_pair_base_from_current_month_theta_instead_of_released_is_caught():
    assert TWT.base_problems(wrap=_current_month_theta) != []


def test_m13_f_fr_base_from_current_theta_is_caught_by_independent_g():
    def mut(ctx):
        th_a = np.tile(ctx.rck[list(H.CM.NAMES["CK"])].to_numpy(float)[-1], (len(ctx.rv), 1))
        V = ctx.view(np.arange(len(ctx.rv)))
        mr, _ = H.released_parts(H.SY.synth_data(len(ctx.rv), 3, np.zeros(6))[0], th_a)
        ctx.lnf0 = RL.ln_f(torch.log(torch.as_tensor(ctx.D.c8 * mr)), V).numpy()
    assert WH.rule_problems(mut=mut) != []


# ---- T-M15 T_b ∋ V_b; «1 из 3»; δ = 0 нет в сетке --------------------------------------------------------------------

def test_m15_training_block_includes_validation_is_caught(monkeypatch):
    monkeypatch.setattr(RW, "blocks", lambda P, nb=RW.NB: [(np.asarray(P)[: len(P) - RW.VAL * (nb - b - 1)], V) for b, (T, V) in enumerate(ORIG_BLOCKS(P, nb))])
    assert WH.rule_problems() != []


def test_m15_rule_one_of_three_is_caught(monkeypatch):
    monkeypatch.setattr(RW, "MIN_W", 1)
    assert WH.rule_problems() != []


def test_m15_theta_zero_absent_from_selection_is_caught(monkeypatch):
    def mut(G, rule):
        w = {lam: sum(g < 0 for g in G[lam]) for lam in RW.LAMS}
        return max(RW.LAMS, key=lambda lam: (w[lam], lam)), w
    monkeypatch.setattr(RW, "decide", mut)
    assert WH.rule_problems() != [] and WH.zero_problems() != []


def test_m15_zero_added_to_grid_is_caught_by_protocol_constants(monkeypatch):
    monkeypatch.setattr(TW, "LAMS", (0.0,) + TW.LAMS)
    with pytest.raises(AssertionError):
        TWT.test_constants_follow_spec_protocol()


def test_m15_tie_takes_smaller_lambda_is_caught(monkeypatch):
    def mut(G, rule):
        lam, w = ORIG_DECIDE(G, rule)
        ok = [k for k in RW.LAMS if w[k] >= RW.MIN_W]
        return (min(k for k in ok if w[k] == max(w[j] for j in ok)) if ok else lam), w
    monkeypatch.setattr(RW, "decide", mut)
    assert WH.rule_problems() != []


def test_m15_validation_in_rho_kappa_instead_of_ordinary_qlike_is_caught(monkeypatch):
    monkeypatch.setattr(RL, "ell", lambda rv, lnf: np.minimum(ORIG_ELL(rv, lnf), 0.3))
    assert WH.rule_problems() != []


def test_m15_inclusion_below_630_is_caught(monkeypatch):
    monkeypatch.setattr(TW, "MIN_POOL", 120)
    assert WH.incl_problems() != []
