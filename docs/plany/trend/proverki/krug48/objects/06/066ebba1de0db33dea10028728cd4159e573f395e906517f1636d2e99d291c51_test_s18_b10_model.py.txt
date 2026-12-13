"""S-B10-IMPL-1 (Ж-260), тестировщик: `b10_model` — известные ответы на синтетике (M.G1, M.G2, M.G4). Автор кода тесты не менял. Всё только читает; в сеть и на диск не пишет."""
from types import SimpleNamespace

import torch  # noqa: I001

import numpy as np
import pytest

from models_v2.s18 import b10_model as BM
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
import test_s18_b10_model_h as H
import test_s18_b10_model_rec as REC


def test_constants_and_api_per_spec():
    assert BM.KINDS == ("joint", "pi", "c") and BM.NAMES_B == ("b_0", "b_1") and BM.B_BOUND == 3.0 and BM.SD_B == 0.5


def test_ln_f_known_answers_no_branch_and_state_of_b():
    assert H.lnf_problems(BM) == []


def test_loss_known_answer_both_modes_and_c_delegates_bitwise():
    assert H.loss_problems(BM) == []


@pytest.mark.parametrize("kind", H.KINDS_B)
def test_autograd_equals_finite_differences(kind):
    assert H.grad_problems(BM, kind) == []


@pytest.mark.parametrize("kind", H.KINDS_B)
def test_gradient_in_b_at_zero_known_answer_nonzero(kind):
    assert H.grad_b_at_zero_problems(BM, kind) == []


@pytest.mark.parametrize("kind", H.KINDS_B)
def test_level_score_is_zero_at_theta_b_zero(kind):
    assert H.level_score_problems(BM, kind) == []


def test_omega_known_answer_pit_and_empty_state():
    assert H.omega_problems(BM) == []


def test_view_state_of_d_j_pi_base_and_c0():
    assert H.view_problems(BM) == []


def test_pi_kind_uses_c0_of_the_kind():
    assert H.c0_problems(BM) == []


def test_starts_and_bounds_per_spec():
    assert H.starts_problems(BM) == []


def test_fit_c_equals_fit_r_bitwise_and_runs_shape():
    D, lv, s = H.syn(500, 21, th=np.array([0.2, 0.3, 0.1, 0.0, 0.2, 0.0]))
    V = H.mk_view(BM, D, lv, s)
    c, m = RL.clip_stats(H.x0_of(D, lv, s), np.arange(500))
    v, sp, runs = BM.fit_full(V, "c", 1e-2, c, m, "R", (1.0, 1.0))
    assert np.array_equal(v, RL.fit_r(V, "CK", 1e-2, c, m, "R")[0]) and sp == 0.0 and len(runs) == 1 and runs[0][0] == -1 and np.array_equal(runs[0][3], np.zeros(2))


@pytest.mark.parametrize("kind", H.KINDS_B)
def test_fit_full_runs_best_is_min_loss_and_spread(kind):
    D, lv, s = H.syn(500, 22, th=np.array([0, 0, 0.1, 0, 0, 0.0]), b=(-0.3, 0.3))
    V = H.mk_view(BM, D, lv, s)
    c, m = RL.clip_stats(H.x0_of(D, lv, s), np.arange(500))
    om = BM.omega(V)
    v, sp, runs = BM.fit_full(V, kind, 1e-3, c, m, "R", om)
    Ls = np.array([r[1] for r in runs])
    assert [r[0] for r in runs] == list(RL.SEEDS) and np.isclose(sp, Ls.max() - Ls.min(), rtol=0, atol=1e-15)
    best = runs[int(np.argmin(Ls))]
    assert np.array_equal(v, np.concatenate([best[2], best[3]]) if kind == "joint" else best[3])
    assert abs(float(BM.loss(torch.as_tensor(v), V, kind, 1e-3, c, m, "R", om)) - Ls.min()) <= 1e-12


def test_tie_between_restarts_gives_smaller_r(monkeypatch):
    D, lv, s = H.syn(60, 1)
    V = H.mk_view(BM, D, lv, s)
    monkeypatch.setattr(BM, "minimize", lambda fun, x0, **kw: SimpleNamespace(fun=1.0, x=np.full(len(x0), float(np.sum(x0)))))
    v, sp, runs = BM.fit_full(V, "joint", 1e-2, 2.0, 1.0, "R", (1.0, 1.0))
    assert np.array_equal(v, np.full(8, float(np.sum(BM.starts("joint")[0])))) and sp == 0.0 and [r[0] for r in runs] == [0, 1, 2, 3, 4]


def test_state_without_pairs_gets_b_zero():
    D, lv, s = H.syn(400, 23, th=H.Z6, b=(-0.4, 0.0), p_e=0.0)      # нет пар состояния 1
    V = H.mk_view(BM, D, lv, s)
    c, m = RL.clip_stats(H.x0_of(D, lv, s), np.arange(400))
    v, _, runs = BM.fit_full(V, "joint", 1e-3, c, m, "R", BM.omega(V))
    assert v[7] == 0.0 and all(r[3][1] == 0.0 for r in runs) and v[6] != 0.0


@pytest.mark.parametrize("mode", ("R", "plain"))
def test_synthetic_b_is_recovered_median_of_samples(mode):
    assert REC.recovery_problems(BM, 1e-3, 16, (mode,)) == []


def test_synthetic_level_shift_is_not_absorbed_by_b():
    assert REC.level_not_absorbed_problems(BM) == []


def test_omega_keeps_b_alive_at_lambda_01():
    assert REC.omega_effect_problems(BM) == []


def test_penalty_scale_known_answer_zero_data_term():
    """ω_s·b_s — единицы «сдвига уровня C»: при b = (1, 0), λ = 0,1, ω = (0,5; 9) штраф = 0,1·0,25 + 0 (θ = 0 не штрафуется)."""
    D, lv, s = H.syn(200, 24)
    V = H.mk_view(BM, D, lv, s)
    L1 = float(BM.loss(torch.as_tensor(np.array([1.0, 0.0])), V, "pi", 0.1, np.inf, 1.0, "plain", (0.5, 9.0)))
    L0 = float(BM.loss(torch.as_tensor(np.array([1.0, 0.0])), V, "pi", 0.0, np.inf, 1.0, "plain", (0.5, 9.0)))
    assert abs((L1 - L0) - 0.025) <= 1e-12


def test_real_nest_b_zero_ln_f_equals_r_loss_path():
    """M.G1 на боевом виде: при b = 0 ln_f(θ, 0, V, "joint") против RL.ln_f(RL.lnc_of) — ≤ 1e-15 (ветки в потере нет)."""
    D, lv, s = H.syn(1500, 25)
    V = H.mk_view(BM, D, lv, s)
    for k in range(5):
        th = torch.as_tensor(H.rand_v("joint", 40 + k)[:6])
        d = (BM.ln_f(th, torch.zeros(2, dtype=torch.float64), V, "joint") - RL.ln_f(RL.lnc_of(th, V, "CK"), V)).abs().max()
        assert float(d) <= 1e-15 and CM.NP == 6
