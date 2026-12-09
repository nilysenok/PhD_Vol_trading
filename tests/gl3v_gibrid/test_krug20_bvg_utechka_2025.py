"""Круг 20, части Б–Г (Z46, К23): утечка на настоящих рядах, дата 15.05.2025 (окно 2023-01-02…2025-12-30); см. `test_krug20_bvg_utechka_2019.py`."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug20_bvg as B

D = "2025-05-15"


@pytest.mark.parametrize("h", [1, 5, 22])
def test_utechka_2025_prognoz_na_d_ne_menyaetsya(h):
    r = B.utechka_data(D, gor=(h,))
    assert r[f"utechka_h{h}_2025"] == 0.0
    assert B.utechka_ok(r), r
