"""S-B10-IMPL-2 (Ж-260), тестировщик: мутации разд. 10.3, часть 2 (T13…T19: SC, валидация, ничья, включение, слой X1, C у b10s, ключ `_part`; `mutations.md` № 144, 174, 39/69). Подмена через `monkeypatch`; детектор обязан быть непустым."""
import hashlib
import pathlib

import numpy as np
import pandas as pd
import pytest

from models_v2.s11 import v4_ntp_state as NTP
from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_walk as BW
from models_v2.s18 import b10_walk_m as BWM
from models_v2.s18 import cm_walk as CW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
import test_s18_b10_walk_h as K
import test_s18_b10_walk_h2 as K2

ORIG_DECIDE, ORIG_ELL = W.decide, RL.ell
KEY_FILES = ("s18/b10_walk", "s18/b10_walk_m", "s18/b10_model", "s18/b10_layers", "s18/r_loss", "s18/r_walk", "s18/r_walk_ctx", "s18/cm_model", "s18/cm_walk", "s18/cm_layers", "s15/de_e1_state", "s16/x1_w5_gap", "s16/x1_ya_walk", "s11/v4_ntp_state")


@pytest.fixture(scope="module", autouse=True)
def warm_honest_caches():
    for var, k in (("b10", 3), ("b10f", 3), ("b10f", 8)):
        K.walk_k(var, k)


def b10s_c_problems() -> list:
    rck = pd.read_parquet(W.R_DIR / "rck.parquet")
    a0 = K.active_ms("b10s")[0][0]
    df = BW.assemble("b10s", BW.walk("b10s", positions={a for a, _ in K.mb() if a <= a0}))
    return [] if K.eq(df["C"], rck["C"]) else ["b10s: C ≠ rck.C"]


def skip_key(skip: str):
    def key():
        h, m = hashlib.sha256(), pathlib.Path(BW.__file__).resolve().parents[1]
        for p in KEY_FILES:
            if not p.endswith(skip):
                h.update((m / (p + ".py")).read_bytes())
        return h.hexdigest()[:12]
    return key


def sc_mut(train_all: bool, strict: bool):
    def sc(vw, kind, P):
        Vt, Vv, best, val = vw(P if train_all else P[:-CW.VAL]), vw(P[-CW.VAL:]), None, []
        for lam in BWM.CM.LAMS:
            q = float(RL.ell(Vv.rv.numpy(), BWM.lnf_of(Vv, kind, BWM.fit_set(Vt, kind, lam, "plain")[0])).mean())
            val.append(q)
            if best is None or (q < best[0] if strict else q <= best[0]):
                best = (q, lam)
        return best[1], tuple(val)
    return sc


def test_honest_local_detectors_are_clean():
    assert b10s_c_problems() == [] and K2.key_problems(BW.code_key) == []


def test_t13_training_includes_validation_in_sc_is_caught(monkeypatch):
    a, b = K.active_ms("b10f")[7]
    args = (a, b, *K.prefix("b10f", K.walk_k("b10f", 8), a))
    monkeypatch.setattr(BWM, "sc_choose", sc_mut(True, False))
    assert K.structure_problems("b10f", *args) != []


def test_t14_validation_in_rho_kappa_instead_of_ordinary_qlike_is_caught(monkeypatch):
    monkeypatch.setattr(RL, "ell", lambda rv, lnf: np.minimum(ORIG_ELL(rv, lnf), 0.3))
    assert K2.gain_problems("b10p") != [] and K2.sc_problems() != []


def test_t15_tie_takes_smaller_lambda_is_caught(monkeypatch):     # № 174
    def mut(G, rule):
        lam, w = ORIG_DECIDE(G, rule)
        ok = [k for k in W.LAMS if w[k] >= W.MIN_W]
        return (min(k for k in ok if w[k] == max(w[j] for j in ok)) if ok else lam), w
    with monkeypatch.context() as m:
        m.setattr(W, "decide", mut)
        assert K2.decide_problems("b10") != []
    monkeypatch.setattr(BWM, "sc_choose", sc_mut(False, True))
    assert K2.sc_problems() != []


def test_t16_wrong_inclusion_b10_from_2018_07_or_b10f_from_630_is_caught(monkeypatch):
    assert K2.activity_problems() == []
    with monkeypatch.context() as m:
        m.setitem(BW.VARS, "b10", ("joint", "SC", "cfg8"))
        assert K2.activity_problems() != []
    with monkeypatch.context() as m:
        m.setitem(BW.VARS, "b10f", ("joint", "R", "cfg8"))
        assert K2.activity_problems() != []
    monkeypatch.setattr(W, "MIN_POOL", 600)
    assert K2.activity_problems() != []     # b10 включён при пуле < 630 (2020-06-01: 607 пар)


def test_t17_x1_layer_over_cfg8_instead_of_new_c_is_caught(monkeypatch):     # № 174
    c8 = K.cx().x["C"].to_numpy(float)
    monkeypatch.setattr(BL, "combine", lambda B, c, pi: NTP.combine(B, c8, pi))
    assert K.assemble_problems("b10", K.walk_k("b10", 3)) != []


def test_t18_b10s_c_not_rck_c_is_caught(monkeypatch):
    monkeypatch.setattr(BW, "c0_of", lambda var, cx: cx.x["C"].to_numpy(float))
    assert b10s_c_problems() != []


def test_t19_part_key_without_b10_layers_or_de_e1_state_is_caught():     # № 39 / 69
    assert K2.key_problems(skip_key("b10_layers")) != [] and K2.key_problems(skip_key("de_e1_state")) != []
