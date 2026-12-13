"""S-T-WALK (Ж-262), тестировщик: градиент `t_model.loss` против центральных разностей (W.G5; спец. 11.3) и подложенные ошибки в потере и обучении."""
import torch  # noqa: I001

import numpy as np
import pytest

from models_v2.s18 import r_loss as RL
from models_v2.s18 import t_model as TM
import test_s18_t_model_h as H

ORIG_LNC = TM.lnc_of


@pytest.mark.parametrize("form", TM.FORMS)
def test_autograd_equals_central_differences_with_pairs_above_ln_kappa(form):
    assert H.grad_problems(form) == []


def test_mutation_detach_in_lnc_is_caught_by_gradient_check(monkeypatch):
    monkeypatch.setattr(TM, "lnc_of", lambda v, V, form: ORIG_LNC(v.detach(), V, form) + 0.0 * v.sum())
    assert any(H.grad_problems(f) != [] for f in ("T", "DT"))


def test_mutation_detach_of_tail_branch_is_caught(monkeypatch):
    """Градиент ветки u > ln κ потерян (detach у хвоста): точки с парами выше ln κ обязательны."""
    orig = RL.rho

    def rho(u, kappa):
        import math
        lk = math.log(kappa)
        body = torch.exp(torch.clamp(u, max=lk)) - u - 1.0
        tail = (kappa - 1.0 - lk) + (kappa - 1.0) * (u.detach() - lk)
        return torch.where(u <= lk, body, tail)
    monkeypatch.setattr(RL, "rho", rho)
    assert orig is not rho and H.grad_problems("T") != []


def test_penalty_is_lambda_times_squared_norm_of_all_parameters():
    D, lv, _ = H.syn(500, 3)
    V = RL.view(D, lv, np.arange(500))
    v = torch.as_tensor(np.array([0.5, 0.5]))
    assert float(TM.loss(v, V, "T", 1e-2, 1.5, 1.0)) - float(TM.loss(v, V, "T", 0.0, 1.5, 1.0)) == pytest.approx(1e-2 * 0.5, abs=1e-12)      # λ‖v‖²
