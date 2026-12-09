"""Круг 19, часть В (Z40, К22): утечка на настоящих рядах, дата 15.04.2025 (окно 2023-01-02…2025-09-30), горизонты h1, h5, h22 — Г7д, Г18д и слои Псо, Осо, Обо (см. `test_krug19_v_utechka_2019`)."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug19_v as K


def test_utechka_2025_prognoz_na_d_ne_menyaetsya():
    r = K.utechka_data("2025-04-15")
    assert {k: v for k, v in r.items() if k.startswith("utechka")} == {f"utechka_h{h}_2025": 0.0 for h in (1, 5, 22)}
    assert len([k for k in r if k.startswith("aktiven")]) == 18 and all(v == 1.0 for k, v in r.items() if k.startswith("aktiven"))
