"""Круг 20, часть А (Z45, К23): утечка на настоящих рядах, дата 15.05.2025 (окно 2023-01-02…2025-12-30); см. `test_krug20_a_utechka_2019`."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug20_a as K

D = "2025-05-15"


@pytest.mark.parametrize("h", [1, 5, 22])
def test_utechka_2025_prognoz_na_d_ne_menyaetsya(h):
    r = K.utechka_data(D, gor=(h,))
    assert r[f"utechka_h{h}_2025"] == 0.0
    if h != 22:
        assert r[f"aktiven_sg_h{h}_2025"] == 1.0 and r[f"aktiven_kontrol_h{h}_2025"] == 1.0
