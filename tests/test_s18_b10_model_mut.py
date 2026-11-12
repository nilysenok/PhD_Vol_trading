"""S-B10-IMPL-1 (Ж-260, разд. 10.2), тестировщик: мутации `b10_model`. Каждая подложена monkeypatch (файлы models_v2 не правятся; mutations.md № 144, 145); детектор из `test_s18_b10_model_h` обязан быть непустым. На честном коде — пуст."""
import math

import torch  # noqa: I001

import numpy as np

from models_v2.s18 import b10_model as BM
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
import test_s18_b10_model_h as H
import test_s18_b10_model_rec as REC

ORIG_VIEW, ORIG_OMEGA, ORIG_LOSS = BM.view, BM.omega, BM.loss


def _ln_f_with(pi_of):
    def ln_f(theta, b, V, kind):
        if kind == "c":
            return RL.ln_f(RL.lnc_of(theta, V, "CK"), V)
        lnc = torch.log(V.c0) if kind == "pi" else torch.log(V.c0 * CM.forward(theta, V, "CK")["M"])
        pi = pi_of(b, V)
        return (1.0 - pi) * V.l_lnb + pi * lnc + V.l_bg
    return ln_f


def test_honest_detectors_are_clean():
    assert H.lnf_problems(BM) == [] and H.loss_problems(BM) == [] and H.omega_problems(BM) == [] and H.view_problems(BM) == [] and H.c0_problems(BM) == [] and H.starts_problems(BM) == []
    assert all(H.grad_problems(BM, k) == [] and H.grad_b_at_zero_problems(BM, k) == [] for k in H.KINDS_B)


def test_mut_where_branch_in_training_loss_is_caught(monkeypatch):
    """Ветка torch.where(b = 0, π, …) в потере: градиент по b в нуле = 0."""
    monkeypatch.setattr(BM, "ln_f", _ln_f_with(lambda b, V: torch.where(b[V.s] == 0.0, V.l_pi, torch.sigmoid(V.lg + b[V.s]))))
    assert all(H.grad_b_at_zero_problems(BM, k) != [] and H.grad_problems(BM, k) != [] for k in H.KINDS_B)


def test_mut_b10s_x0_by_cfg8_instead_of_c0_is_caught(monkeypatch):
    """У S-B10S ln F(0, 0), ω по cfg8 вместо rck.C (c0 игнорируется): известный ответ с c0 ≠ cfg8."""
    monkeypatch.setattr(BM, "view", lambda D, lv, sel, s, c0=None: ORIG_VIEW(D, lv, sel, s, None))
    assert H.c0_problems(BM) != [] and H.view_problems(BM) != []


def test_mut_foreign_state_b_is_caught(monkeypatch):
    """b чужого состояния (s ↔ 1 − s)."""
    monkeypatch.setattr(BM, "ln_f", _ln_f_with(lambda b, V: torch.sigmoid(V.lg + b[1 - V.s])))
    assert H.lnf_problems(BM) != [] and REC.recovery_problems(BM, 1e-3, 4, ("plain",)) != []


def test_mut_state_of_day_t_plus_instead_of_d_j_is_caught(monkeypatch):
    """Состояние дня t⁺ (следующая строка) вместо d_j."""
    def view(D, lv, sel, s, c0=None):
        return ORIG_VIEW(D, lv, sel, np.roll(np.asarray(s, int), -1), c0)
    monkeypatch.setattr(BM, "view", view)
    assert H.view_problems(BM) != [] and REC.recovery_problems(BM, 1e-3, 4, ("plain",)) != []


def test_mut_pi_of_day_t_plus_instead_of_d_j_is_caught(monkeypatch):
    """π^base дня t⁺ вместо d_j в логите доверия (класс № 145)."""
    def view(D, lv, sel, s, c0=None):
        V = ORIG_VIEW(D, lv, sel, s, c0)
        V.lg = torch.as_tensor(np.log(lv.pi / (1.0 - lv.pi))[np.minimum(np.asarray(sel) + 1, len(lv.pi) - 1)])
        return V
    monkeypatch.setattr(BM, "view", view)
    assert H.view_problems(BM) != [] and H.lnf_problems(BM) != []


def test_mut_omega_one_is_caught(monkeypatch):
    """ω = 1 (без масштаба): при λ = 0,1 b тождественно гасится."""
    monkeypatch.setattr(BM, "omega", lambda V, T=None: (1.0, 1.0))
    assert H.omega_problems(BM) != [] and REC.omega_effect_problems(BM, 3) != []


def test_mut_omega_over_all_dates_not_t_is_caught(monkeypatch):
    """ω по всем датам, а не по T (не PIT)."""
    monkeypatch.setattr(BM, "omega", lambda V, T=None: ORIG_OMEGA(V, None))
    assert H.omega_problems(BM) != []


def test_mut_penalty_of_b_not_passed_is_caught(monkeypatch):
    """Штраф b не передан: L = mean ρ + λ‖θ‖² без Σ(ω b)²."""
    def loss(v, V, kind, lam, c, m, mode="R", omega=(1.0, 1.0), shift=0.0):
        return ORIG_LOSS(v, V, kind, lam, c, m, mode, (0.0, 0.0), shift)
    monkeypatch.setattr(BM, "loss", loss)
    assert H.loss_problems(BM) != []


def test_mut_detach_in_tail_branch_is_caught(monkeypatch):
    """detach в ветке u > ln κ (класс № 144): градиент по хвостовым парам теряется."""
    def rho(u, kappa):
        lk = math.log(kappa)
        tail = (kappa - 1.0 - lk) + (kappa - 1.0) * (u.detach() - lk)
        return torch.where(u <= lk, torch.exp(torch.clamp(u, max=lk)) - u - 1.0, tail)
    monkeypatch.setattr(RL, "rho", rho)
    assert all(H.grad_problems(BM, k) != [] for k in H.KINDS_B)


def test_mut_starts_not_cm_x0_is_caught(monkeypatch):
    """Старты θ ≠ CM._x0("CK", r) (другое зерно и разброс)."""
    def starts(kind, seeds=RL.SEEDS):
        th = lambda r: np.zeros(6) if r == 0 else np.random.default_rng(r + 1).normal(0.0, 0.05, 6)
        b = lambda r: np.zeros(2) if r == 0 else np.clip(np.random.default_rng(1000 + r).normal(0.0, BM.SD_B, 2), -3.0, 3.0)
        return [np.concatenate([th(r)] * (kind != "pi") + [b(r)] * (kind != "c")) for r in seeds]
    monkeypatch.setattr(BM, "starts", starts)
    assert H.starts_problems(BM) != []


def test_mut_starts_of_b_not_rng_1000_plus_r_is_caught(monkeypatch):
    """Старты b не из default_rng(1000 + r)."""
    orig = BM.starts
    monkeypatch.setattr(BM, "starts", lambda kind, seeds=RL.SEEDS: [x + (np.arange(len(x)) >= (6 if kind == "joint" else 0)) * (kind != "c") * 0.01 * (r > 0) for r, x in zip(seeds, orig(kind, seeds))])
    assert H.starts_problems(BM) != []
