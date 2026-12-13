"""W15-DR, тестировщик: ворота свойства уровня (mean_T A = 1, nclip) в рабочем пути видят подмену строки применения множителя (дефект D1 из BD, `test_s18_wbd_chk.py::test_property_gate_blind_to_applied_multiplier`).
Рабочие пути: `run` до записи и `check()` вызывают `SW._prop_bad(D, walk(...))`; `--pre` level (`wdr_chk.k_level`) — тот же `_prop_bad` на walk.
Мутант — копия `wdr_walk` с заменой строки `lnA[okR], m, nclip = SM.final(hT, hR)`; в `lev` показатель dA_T считается отдельно из `SM.prop(hT)` (функция hT, не применённый lnA).
Seeds: 85120 (мир эффекта). «k_T применён» на оптимуме эквивалентен (|k_T| ~ 6e-13), поэтому ему задан θ (th_of), не оптимум; допуск 95100…95199 не вызывается."""
from __future__ import annotations

import pytest

import s18_wdr_helpers as H
from models_v2.s18 import wdr_walk as DW
from models_v2.s18 import wk_syn as KS

guard = H.guard
ANCHOR = "lnA[okR], m, nclip = SM.final(hT, hR)"
MUT_A = [(ANCHOR, "hc = hT.mean()\n            lnA[okR], m, nclip = np.clip(hR - hc, (hT - hc).min(), (hT - hc).max()), hc, 0")]
MUT_K = [(ANCHOR, "lnA[okR], m, nclip = SM.final(hT, hR)\n            kT = float(np.log(np.mean(U[T] * np.exp(-hT))))\n            lnA[okR] += kT\n            m -= kT")]
FORCED = lambda X, e, a: __import__("numpy").array([0.3, 0.2])  # noqa: E731
_C: dict = {}


def world():
    if "w" not in _C:
        D = H.world(DW)
        _C["w"] = KS.with_rv(D, DW.eff(D, 85120, "u"))
    return _C["w"]


def test_honest_gate_clean():
    """Честный путь: ворота пусты и на оптимуме, и при заданном θ."""
    Ds = world()
    assert DW.SW._prop_bad(Ds, DW.walk(Ds, "wdr1")) == []
    assert DW.SW._prop_bad(Ds, DW.walk(Ds, "wdr1", th_of=FORCED)) == []


def test_gate_blind_to_clip_h_minus_mean(tmp_path):
    W = H.mutant(tmp_path, "wdr_walk", MUT_A)
    D = world()
    assert W.SW._prop_bad(D, W.walk(D, "wdr1")), "ворота mean_T A = 1 не видят мутанта (а) в строке применения"


def test_gate_blind_to_kT_applied_forced_theta(tmp_path):
    W = H.mutant(tmp_path, "wdr_walk", MUT_K)
    D = world()
    assert W.SW._prop_bad(D, W.walk(D, "wdr1", th_of=FORCED)), "ворота mean_T A = 1 не видят «k_T применён» (θ задан)"


def test_pre_level_blind_to_clip_h_minus_mean(tmp_path):
    C = H.mutant(tmp_path, "wdr_chk", [])
    C.DW = H.mutant(tmp_path, "wdr_walk", MUT_A, "w")
    C._C.clear()
    bad = C.k_level()
    assert any("[" in b and "mean_T A" in b for b in bad), "`--pre` level не видит мутанта (а) в рабочем пути: %s" % bad[:2]
