"""Круг 20, части Б–Г (Z46, К23): утечка на настоящих рядах, дата 15.06.2022 (окно 2020-01-02…2023-03-31; экспирация 16.06.2022 и заседание 10.06.2022 вокруг d); см. `test_krug20_bvg_utechka_2019.py`."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug20_bvg as B

D = "2022-06-15"


@pytest.mark.parametrize("h", [1, 5, 22])
def test_utechka_2022_prognoz_na_d_ne_menyaetsya(h):
    r = B.utechka_data(D, gor=(h,))
    assert r[f"utechka_h{h}_2022"] == 0.0
    assert B.utechka_ok(r), r
