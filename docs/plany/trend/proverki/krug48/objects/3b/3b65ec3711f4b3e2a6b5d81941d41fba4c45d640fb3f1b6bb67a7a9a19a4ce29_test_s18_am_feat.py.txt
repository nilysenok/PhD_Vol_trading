"""AM-FEAT, синтетика (AM_AUDIT разд. 1.2 п. 5–7; S_AM_SPEC разд. 2, 10; гейт F.G2; мутации AM-M3 граница, AM-M9, AM-M10).
`amean(x, a, seg, L) -> (X^A, span, trunc)` проверяется на известных ответах, посчитанных вручную, и против независимого эталона."""
import numpy as np
import pytest

import s18_am_feat_helpers as H
from models_v2.s9 import hv2_dec as DC


def am(x, a, seg, L):
    X, span, trunc = H.mod().amean(np.asarray(x, float), np.asarray(a, float), np.asarray(seg), L)
    return np.asarray(X, float), np.asarray(span), np.asarray(trunc)


def test_known_answer_audit_example_5_2_span_3():
    # x = 1..6, a = (1, 1, 1, 2, 0,5, 1), L = 2, d = 5: τ = (3,5; 1,5; 1; 0) для s = 2..5, w = (0; 0,5; 1; 1)
    X, span, _ = am([1, 2, 3, 4, 5, 6], [1, 1, 1, 2, 0.5, 1], [0] * 6, 2)
    assert abs(X[5] - (6 + 5 + 0.5 * 4) / 2.5) <= 1e-15 and abs(X[5] - 5.2) <= 1e-15
    assert span[5] == 3


def test_known_answer_other_hand_values():
    # d = 4, L = 2: τ(4)=0, τ(3)=a4=0,5, τ(2)=a3+a4=2,5 ⇒ w = (1; 1; 0): X = (5 + 4)/2 = 4,5, span 2
    X, span, _ = am([1, 2, 3, 4, 5, 6], [1, 1, 1, 2, 0.5, 1], [0] * 6, 2)
    assert abs(X[4] - 4.5) <= 1e-15 and span[4] == 2
    # a ≡ 4 (часы идут быстро), L = 5, d = 5: τ(5)=0, τ(4)=4, τ(3)=8 ⇒ w = (1; 1; 0): X = (6 + 5)/2
    X, span, _ = am([1, 2, 3, 4, 5, 6, 7], [4] * 7, [0] * 7, 5)
    assert np.isnan(X[:4]).all() and abs(X[6] - 6.5) <= 1e-15 and span[6] == 2
    # a ≡ 0,25 (медленные часы), L = 5, d = 9 (10 строк): окно охватывает 20 сессий, но их только 10 — усечено началом ряда
    x = np.arange(1.0, 11.0)
    X, span, trunc = am(x, [0.25] * 10, [0] * 10, 5)
    assert np.isnan(X[:4]).all()
    # d = 9: τ(s) = 0,25·(9 − s), w = 1 пока τ ≤ 4 ⇒ s ≥ −7 — все 10 строк с весом 1: среднее 5,5
    assert abs(X[9] - 5.5) <= 1e-15 and span[9] == 10 and trunc[9]


def test_fractional_weight_is_continuous_in_a():
    a0 = np.array([1, 1, 1, 2, 0.5, 1.0])
    x = np.arange(1.0, 7.0)
    prev = None
    for eps in (0.0, 1e-9):
        a = a0.copy()
        a[4] += eps
        X = am(x, a, [0] * 6, 2)[0][5]
        if prev is not None:
            assert abs(X - prev) < 1e-7
        prev = X


@pytest.mark.parametrize("L", (5, 22))
def test_a_equal_one_gives_wmean_mask_and_values_boundary(L):
    rng = np.random.default_rng(1)
    x = np.exp(rng.normal(0, 1, 400))
    x[:9] = np.nan
    seg = (np.arange(400) >= 230).astype(int)
    X, span, trunc = am(x, np.ones(400), seg, L)
    wm = DC.wmean(x, seg, L)
    m = np.isfinite(wm)
    assert np.array_equal(np.isfinite(X), m)
    assert np.max(np.abs(X[m] / wm[m] - 1.0)) <= 1e-13
    assert (span[m] == L).all()  # граница окна: ровно L строк (L − τ − 1)
    assert not trunc[m][np.flatnonzero(m) < 230].any()  # в сегменте 0 окно ни во что не упирается (NaN-голова — не граница сегмента)
    # в сегменте 1 при a ≡ 1 окно L строк упирается в начало лишь на первой дате, где оно целиком в сегменте (d = 230 + L − 1)
    assert list(np.flatnonzero(trunc)) == [230 + L - 1]


@pytest.mark.parametrize("L", (5, 22))
def test_random_a_equals_independent_reference_two_segments_nan_head(L):
    rng = np.random.default_rng(L)
    n = 500
    x = np.exp(rng.normal(0, 1, n))
    x[:11] = np.nan
    a = np.exp(rng.uniform(np.log(0.25), np.log(4.0), n))
    a[260:300] = 0.4  # медленные часы у начала сегмента 1: окно упирается в разрыв
    seg = (np.arange(n) >= 260).astype(int)
    X, span, trunc = am(x, a, seg, L)
    rX, rsp, rtr, _ = H.ref(x, a, seg, L)
    assert np.array_equal(np.isfinite(X), np.isfinite(rX))
    m = np.isfinite(rX)
    assert np.max(np.abs(X[m] / rX[m] - 1.0)) <= 1e-12
    assert np.array_equal(span[m], rsp[m])
    assert (span[m] >= 2).all() and (span[m] > L).any() and (span[m] < L).any()  # окна и длиннее, и короче календарных — не вырожден


def test_trunc_flag_means_window_touches_segment_start_audit_3_2():
    """Окно «упирается в начало сегмента» (AM_AUDIT 3.2: 34 даты D_M 2022-04-29…2022-06-22 ВКЛЮЧИТЕЛЬНО): первая сессия сегмента входит
    с весом > 0, в том числе дробным. a = 0,75, L = 2, сегмент 1 начинается со строки 3: d = 4 (τ_f = 0,75, w_f = 1), d = 5 (τ_f = 1,5, w_f = 0,5 —
    дробный вес, как у 22.06.2022), d = 6 (τ_f = 2,25, w_f = 0 — окно целиком внутри сегмента, не упёрлось)."""
    X, span, trunc = am(np.arange(1.0, 10.0), np.full(9, 0.75), [0] * 3 + [1] * 6, 2)
    assert [bool(trunc[d]) for d in (4, 5, 6, 7)] == [True, True, False, False]
    assert [int(span[d]) for d in (4, 5, 6)] == [2, 3, 3]
    assert abs(X[5] - (6 + 5 + 0.5 * 4) / 2.5) <= 1e-15  # = 5,2


def test_age_excludes_own_turnover_am_m10():
    x = [1, 2, 3, 4, 5, 6]
    # a_3 = 2: сессия 3 в окне d = 5 имеет τ = a_4 + a_5 = 1,5 (оборот самой сессии 3 вес не меняет) ⇒ w = 0,5; сессия 2: τ = 3,5 ⇒ 0
    assert abs(am(x, [1, 1, 1, 2, 0.5, 1], [0] * 6, 2)[0][5] - 5.2) <= 1e-15
    # a_3 = 0,25: вес сессии 3 тот же 0,5, а сессия 2 теперь τ = 1,75 ⇒ w = 0,25: (6 + 5 + 2 + 0,75) / 2,75 = 5
    assert abs(am(x, [1, 1, 1, 0.25, 0.5, 1], [0] * 6, 2)[0][5] - 13.75 / 2.75) <= 1e-15
    # мутант τ = Σ_{i=s..d} дал бы здесь w(3) = 0 (τ = 3,5) и 5,5 вместо 5,2
    # a_d (оборот самой сессии d) «старит» только более ранние: a_5 = 100 ⇒ w(4) = 0, остаётся одна сессия d с весом 1
    X, span, _ = am(x, [1, 1, 1, 2, 0.5, 100.0], [0] * 6, 2)
    assert X[5] == 6.0 and span[5] == 1


def test_window_does_not_cross_gap_segment_am_m9():
    x = np.arange(1.0, 11.0) * 10
    seg = [0] * 4 + [1] * 6
    a = [0.5] * 10  # окно 5 единиц = 10 сессий: в сегменте 1 их только 6
    X, span, trunc = am(x, a, seg, 5)
    assert np.isnan(X[:4]).all() and np.isnan(X[4:8]).all()  # календарное окно 5 в сегменте 1 набрано с 9-й строки (индекс 8)
    # d = 8: τ_max = 0,5·4 = 2 < 5 ⇒ окно 10 сессий усечено началом сегмента: строки 4…8, строка 3 (сегмент 0) не входит
    assert abs(X[8] - x[4:9].mean()) <= 1e-12 and span[8] == 5 and bool(trunc[8])
    assert abs(X[9] - x[4:10].mean()) <= 1e-12 and span[9] == 6 and bool(trunc[9])


def test_gap_segment_truncation_flag_and_no_leak_of_previous_segment_values():
    x = np.concatenate([np.full(6, 1e6), np.arange(1.0, 8.0)])  # значения сегмента 0 огромные: любая склейка видна сразу
    seg = [0] * 6 + [1] * 7
    X, span, trunc = am(x, np.full(13, 0.5), seg, 5)
    m = np.isfinite(X[6:])
    assert (X[6:][m] < 10).all()
    assert trunc[10:].all()
    assert (span[10:] == np.array([5, 6, 7])).all()


def test_returns_are_arrays_of_input_length_and_input_not_mutated():
    x, a, seg = np.arange(1.0, 31.0), np.full(30, 1.3), np.zeros(30, int)
    x0, a0 = x.copy(), a.copy()
    X, span, trunc = H.mod().amean(x, a, seg, 5)
    assert len(X) == len(span) == len(trunc) == 30
    assert np.array_equal(x, x0) and np.array_equal(a, a0)
    assert np.asarray(trunc).dtype == bool
