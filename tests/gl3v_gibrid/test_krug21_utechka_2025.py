"""Круг 21 (Z48, К24): утечка на настоящих рядах, дата 15.05.2025 (окно 2023-01-02…2025-12-30). Прогноз всех вариантов и составляющих на строках date ≤ d не меняется при подмене входов после d; исходные Ог (h5, h22) и Лп действуют на проверяемых строках,
подмена меняет их ряды после d; каждый горизонт — отдельный тест (хук снимает тест дольше 60 с)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.gibrid import krug21 as K

D = "2025-05-15"


@pytest.mark.parametrize("h", [1, 5, 22])
def test_utechka_2025_prognoz_na_d_ne_menyaetsya(h):
    r = K.utechka_data(D, gor=(h,))
    assert r[f"utechka_h{h}_2025"] == 0.0
    assert K.utechka_ok(r), r
