"""TA-CORE: известный ответ рекурсии и независимые эталоны (гейт C.G3; TA_AUDIT разд. 1.2; TA-M11, TA-M12, TA-M16).
`series` на синтетике = `ta_spec_chk.ta_run_ref` (TA, TAP — побитно; TAC — ā своей рукой, ≤ 1e-12), b у S-TAX — независимый выбор по 126 закрытым парам."""
import numpy as np
import pytest
from scipy.special import expit, logit

import test_s18_ta_core_h as H


def test_spec_formula_known_answer_three_pairs():
    from models_v2.s18 import ta_spec_chk as CK
    assert CK.chk_formula() == []


@pytest.fixture(scope="module")
def syn():
    inp = H.inp_real()
    inp["a"] = np.clip(np.exp(np.random.default_rng(5).normal(0.0, 0.5, len(inp["a"]))), 0.25, 4.0)  # a ≠ ash: источник часов виден
    y = H.synth_y(11)
    return inp, y


@pytest.mark.parametrize("kind, src", (("TA", "a"), ("TAP", "ash")))
def test_series_equals_independent_reference_bitwise(syn, kind, src):
    inp, y = syn
    out = H.mod().series(kind, y, inp=inp)
    ref = H.ref_series(kind, y, inp, a_src=np.asarray(inp[src], float))
    assert np.array_equal(out["pi"], ref["pi"])
    assert np.array_equal(out["alpha"][:, 0], ref["a0"]) and np.array_equal(out["alpha"][:, 1], ref["a1"])


def test_tac_equals_reference_with_abar_from_closed_pairs_at_month_start(syn):
    """ā по 126 закрытым парам состояния на начало месяца (TA-M11: «по всем парам» / «не закрытым» даёт другой ряд); часы — a, не ash (TA-M16)."""
    inp, y = syn
    out = H.mod().series("TAC", y, inp=inp)
    ab = H.abar_ref(np.asarray(inp["a"], float), np.asarray(inp["s"], int), inp["d"], inp["t_plus"])
    ref = H.ref_series("TAC", y, inp, abar=ab)
    assert np.max(np.abs(np.asarray(out["pi"]) - ref["pi"])) <= 1e-12
    assert np.array_equal(out["alpha"][:, 0], ref["a0"]) and np.array_equal(out["alpha"][:, 1], ref["a1"])
    assert np.max(np.abs(np.asarray(out["abar"], float).reshape(len(y), 2) - ab)) <= 1e-12
    assert np.any(np.abs(ab - 1.0) > 0.05)  # на этих данных ā ≠ 1 (иначе тест неразличим, № 184)


def test_tac_does_not_read_ash(syn):
    inp, y = syn
    base = H.mod().series("TAC", y, inp=inp)["pi"]
    assert np.array_equal(base, H.mod().series("TAC", y, inp=dict(inp, ash=np.ones(len(y))))["pi"])


def test_abar_uses_closed_pairs_only_not_all_pairs(syn):
    """TA-M11 прямо: ā на первый день месяца не зависит от a пар с t⁺ > первого дня месяца."""
    inp, y = syn
    ms = H.month_start_idx(inp["d"])
    b = int(ms[40])
    later = np.asarray(inp["t_plus"]) > inp["d"][b]
    a2 = np.asarray(inp["a"], float).copy()
    a2[later] *= 3.0
    ab1 = np.asarray(H.mod().series("TAC", y, inp=inp)["abar"], float).reshape(len(y), 2)
    ab2 = np.asarray(H.mod().series("TAC", y, inp=dict(inp, a=a2))["abar"], float).reshape(len(y), 2)
    assert np.array_equal(ab1[b], ab2[b])
    assert not np.array_equal(ab1[-1], ab2[-1])  # положительный контроль: поздние месяцы видят порчу


def _b_ref(pi, y, inp):
    """Независимый выбор b: argmin средней ℓ(RV_j, combine(M, C, σ(logit π_j + b·q_j))) по последним VAL закрытым парам (оба состояния); ничья — первый в списке."""
    from models_v2.s11.v4_ntp_state import combine
    n = len(y)
    d, tp, q = inp["d"], np.asarray(inp["t_plus"]), np.asarray(inp["q"], float)
    loss = {b: H.ql(y, combine(inp["M"], inp["C"], pi if b == 0.0 else expit(logit(pi) + b * q))) for b in H.BS}
    out = np.zeros(n)
    ms = list(H.month_start_idx(d)) + [n]
    for b0, b1 in zip(ms[:-1], ms[1:]):
        js = list(H.closed_by(tp, d[b0]))[-H.VAL:]
        out[b0:b1] = 0.0 if not js else H.BS[int(np.argmin([float(np.mean(loss[b][js])) for b in H.BS]))]
    return out


def test_tax_b_and_pi_equal_independent_reference(syn):
    """b — по парам, закрытым к первому дню месяца (TA-M12: «по всем парам» / t⁺ > D даёт другой b)."""
    inp, y = syn
    inp = dict(inp, q=np.log(np.asarray(inp["a"], float)))
    base = H.mod().series("TA1", y, inp=inp)
    out = H.mod().series("TAX", y, inp=inp)
    bref = _b_ref(base["pi"], y, inp)
    assert np.array_equal(np.asarray(out["b"], float), bref)
    assert np.any(bref != 0.0)  # выбор не вырожден
    want = np.where(bref == 0.0, base["pi"], expit(logit(base["pi"]) + bref * inp["q"]))
    assert np.max(np.abs(np.asarray(out["pi"]) - want)) <= 1e-12
