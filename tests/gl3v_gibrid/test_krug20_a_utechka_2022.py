"""Круг 20, часть А (Z45, К23): утечка на настоящих рядах, дата 15.06.2022 (окно 2020-01-02…2023-03-31); см. `test_krug20_a_utechka_2019`."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug20_a as K

D = "2022-06-15"


@pytest.mark.parametrize("h", [1, 5, 22])
def test_utechka_2022_prognoz_na_d_ne_menyaetsya(h):
    r = K.utechka_data(D, gor=(h,))
    assert r[f"utechka_h{h}_2022"] == 0.0
    if h != 22:
        assert r[f"aktiven_sg_h{h}_2022"] == 1.0 and r[f"aktiven_kontrol_h{h}_2022"] == 1.0
