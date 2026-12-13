"""S-B10-IMPL-2 (Ж-260), тестировщик: мутации разд. 10.3 (`mutations.md` № 164, 102, 99, 100, 101, 144, 146, 174, 39/69). Каждая подложена через `monkeypatch` на боевой путь `b10_walk` / `b10_walk_m` / слои;
детектор из `test_s18_b10_walk_h*` обязан быть непустым. Честные детекторы чисты — `test_s18_b10_walk*.py`. Тест-id T2…T19 — гейты `GATES_B10_IMPL2_T.md`."""
import copy
import types

import numpy as np
import pytest

from models_v2.s15 import de_e1_state as E1
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_walk as BW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
import test_s18_b10_walk_h as K
import test_s18_b10_walk_h2 as K2

ORIG_BLOCKS, ORIG_POOL, ORIG_STATE, ORIG_CPOOL = W.blocks, RL.pool_of, BL.state, YA.closed_pool


@pytest.fixture(scope="module", autouse=True)
def warm_honest_caches():
    """Честные проходы кэшируются до любой подмены: мутант не должен попасть в `walk_k` (иначе порча других тестов)."""
    for var, k in (("b10", 3), ("b10p", 3), ("b10c", 3), ("b10s", 3), ("b10f", 3), ("b10f", 8)):
        K.walk_k(var, k)


def month(var, k=3):
    a, b = K.active_ms(var)[k - 1]
    return (a, b, *K.prefix(var, K.walk_k(var, k), a))


def pit_and_structure(var):
    return K2.pit_problems(var) + K.structure_problems(var, *month(var))


def leak_102() -> list:
    """Известный ответ: RV собственной пары k (t⁺ > d_k) не входит в π^base дней ≤ k; sanity: π^base дней > k от неё зависит."""
    x, n, k = K.cx().x, len(K.cx().x), 900
    x2 = x.copy()
    x2.loc[x2.index[k], "rv"] *= 7.0
    z = np.zeros((n, 2))
    l1, l2 = BL.layers(x, x["C"], K.cx().gap, z), BL.layers(x2, x["C"], K.cx().gap, z)
    assert not K.eq(l1["pi_base"][k + 1:], l2["pi_base"][k + 1:])
    return [] if K.eq(l1["pi_base"][: k + 1], l2["pi_base"][: k + 1]) else ["π^base дня ≤ k зависит от RV пары k (t⁺ > d_k): доверие по незакрытой паре"]


def blocks_with_v(P, nb=W.NB):
    return [(np.asarray(P)[: len(P) - W.VAL * (nb - b - 1)], V) for b, (T, V) in enumerate(ORIG_BLOCKS(P, nb))]


def test_honest_local_detector_is_clean():
    assert leak_102() == []


def test_t2a_closed_plus_one_in_pool_is_caught(monkeypatch):     # № 164
    monkeypatch.setattr(YA, "closed_date", lambda tp, d: d)
    assert K2.pit_problems("b10") != [] and K.structure_problems("b10", *month("b10")) != [] and K.structure_problems("b10f", *month("b10f")) != []


def test_t3_n102_trust_by_unclosed_pair_is_caught(monkeypatch):
    assert leak_102() == []
    monkeypatch.setattr(E1, "closed_date", lambda tp, d: d)
    assert leak_102() != []


def test_t4_n99_validation_block_in_training_is_caught(monkeypatch):
    monkeypatch.setattr(W, "blocks", blocks_with_v)
    assert K.structure_problems("b10", *month("b10")) != [] and K.structure_problems("b10p", *month("b10p")) != []


def test_t5_n100_final_without_last_126_pairs_is_caught(monkeypatch):
    args, args_f = month("b10"), month("b10f")     # честный префикс — до подмены
    with monkeypatch.context() as m:
        m.setattr(RL, "pool_of", lambda arch, D, x, a: ORIG_POOL(arch, D, x, a)[:-126])
        assert K.structure_problems("b10", *args) != []
    shim = types.SimpleNamespace(**vars(YA))     # подмена только в `b10_walk`, слои W5 используют прежний `closed_pool`
    shim.closed_pool = lambda tp, d, D: ORIG_CPOOL(tp, d, D)[:-126]
    monkeypatch.setattr(BW, "YA", shim)
    assert K.structure_problems("b10f", *args_f) != []


def test_t6_n101_selection_sees_pairs_after_D_is_caught(monkeypatch):
    def pool(arch, D, x, a):
        tp = x["t_plus"].to_numpy("datetime64[ns]")
        p = np.flatnonzero(tp <= x["d"].to_numpy("datetime64[ns]")[a] + np.timedelta64(30, "D"))
        return p[np.argsort(tp[p], kind="stable")]
    monkeypatch.setattr(RL, "pool_of", pool)
    assert K2.pit_problems("b10") != [] and K.structure_problems("b10p", *month("b10p")) != []


def test_t7_archive_state_in_training_is_caught(monkeypatch):
    monkeypatch.setattr(BW, "lv_of", lambda cx, c0, a, C, Bd: RL.level_arrays("CK", x=cx.x))
    assert all(K.state_problems(v) != [] for v in ("b10", "b10c", "b10f"))


def test_t8_counterfactual_state_over_current_c_is_caught(monkeypatch):
    monkeypatch.setattr(BW, "lv_of", lambda cx, c0, a, C, Bd: ORIG_STATE(BL.layers(cx.x, np.asarray(c0) * 1.2, cx.gap, np.zeros_like(Bd)), cx.gap))
    assert K.state_problems("b10") != [] and K.state_problems("b10c") != []


def test_t9_beta_archive_and_w5_over_x1_without_pi_tilde_are_caught(monkeypatch):
    def st(lay, gap):
        lv = copy.copy(ORIG_STATE(lay, gap))
        lv.bg = RL.level_arrays("CK", x=K.cx().x).bg
        return lv
    with monkeypatch.context() as m:
        m.setattr(BL, "state", st)
        assert K.state_problems("b10") != []
    monkeypatch.setattr(BL, "calib", lambda pi_base, s, b_day: np.asarray(pi_base, float))
    assert K.assemble_problems("b10", K.walk_k("b10", 3)) != []


def test_t10_coordinates_state_pi_of_issued_b_instead_of_pi_base_is_caught(monkeypatch):     # аналог № 146
    monkeypatch.setattr(BL, "state", lambda lay, gap: ORIG_STATE(lay.assign(pi_base=lay["pi"]), gap))
    assert K.state_problems("b10") != [] and K.state_problems("b10s") != []


def test_t11_zero_element_absent_from_grid_is_caught(monkeypatch):
    def mut(G, rule):
        w = {lam: sum(g < 0 for g in G[lam]) for lam in W.LAMS}
        return max(W.LAMS, key=lambda lam: (w[lam], lam)), w
    monkeypatch.setattr(W, "decide", mut)
    assert K2.decide_problems("b10") != []


def test_t12_rule_one_of_three_is_caught(monkeypatch):
    monkeypatch.setattr(W, "MIN_W", 1)
    assert K2.decide_problems("b10") != [] and K2.decide_problems("b10p") != []
