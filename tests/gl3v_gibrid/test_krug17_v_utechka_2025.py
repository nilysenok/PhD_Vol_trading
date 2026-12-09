"""Круг 17, часть В (Z32, К20): утечка на настоящих рядах, дата 15.04.2025 (окно 2023-01-02…2025-09-30), горизонты h1, h5, h22: прогноз Г7д, Г16д и слоя Об на строках date ≤ d не меняется при подмене входов после d, включая объём."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug17_v as K


def test_utechka_2025_prognoz_na_d_ne_menyaetsya():
    r = K.utechka_data("2025-04-15")
    assert {k: v for k, v in r.items() if k.startswith("utechka")} == {f"utechka_h{h}_2025": 0.0 for h in (1, 5, 22)}
    assert all(v == 1.0 for k, v in r.items() if k.startswith("aktiven"))
