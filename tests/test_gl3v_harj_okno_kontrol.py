"""HARJ-OKNO, контроль: OK.W55 (окно 5,5 года, порог 100 пар) побитно равен рядам K11.Jl15 из `data/regen/gl3v/HARJ/POD/K11/` (full и тест 2019 × h1, h5, h22; все столбцы) и шести контрольным числам задания (6 знаков).
`same_frame(bitwise=True)` видит возмущение в последнем разряде. Мутант M6: окно OK.W55 считается как 5 лет — контроль падает. Реальные данные (панель движка до 31.12.2025), в сеть не ходит."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_gl3 import g3_konst as K
from models_v2.gl3v.harj_okno import ok_metriki as MK, ok_otchet as OT, ok_raschet as RS, ok_spec as S, ok_vyhody as V
from tests.s_harj_pod_kit import killed


@pytest.fixture(scope="module")
def base_series():
    pf, pe = RS.panels()
    return pf, pe, {S.BASE: RS.window_series(S.BASE, pf, pe)}


def test_w55_equals_k11_bitwise(base_series):
    _, _, R = base_series
    res = V.kontrol_k11(R)
    assert set(res) == {f"{k}.h{h}" for k in ("full", "test") for h in S.HORIZONS} and all(res.values()), res


def test_control_numbers_six_digits(base_series):
    _, _, R = base_series
    full = {h: round(MK.row_period(R[S.BASE], h, "A")["m17"], 6) for h in S.HORIZONS}
    assert full == K.CONTROL_FULL, full
    T = MK.test_table({S.BASE: R[S.BASE]})
    assert {h: round(OT.pick(T, "m17_test2019", okno=S.BASE, h=h), 6) for h in S.HORIZONS} == K.CONTROL_TEST


def test_m6_wrong_window_breaks_control(base_series):
    pf, pe, R = base_series
    mut = tuple((w, 5.0 if w == S.BASE else y, lab) for w, y, lab in S.WINDOWS)  # мутант: «5,5 года» считается как 5 лет
    with mock.patch.object(S, "WINDOWS", mut):
        wrong = {S.BASE: RS.window_series(S.BASE, pf, pe)}
    assert not all(V.kontrol_k11(wrong).values()), "контроль не заметил окно 5 лет вместо 5,5"
    assert all(V.kontrol_k11(R).values())


def test_same_frame_sees_last_bit_and_tolerance_mode():
    a = pd.DataFrame({"f": [1.0, 2.0, 3.0], "k": ["x", "y", "z"]})
    b = a.copy()
    b.loc[1, "f"] = np.nextafter(2.0, 3.0)
    assert V.same_frame(a, a.copy(), True) and not V.same_frame(a, b, True) and V.same_frame(a, b, False)
    c = a.assign(k=["x", "y", "w"])
    assert not V.same_frame(a, c, False) and not V.same_frame(a, a.iloc[:2], False)
    assert killed(lambda: (_ for _ in ()).throw(AssertionError()))
