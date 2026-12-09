"""Круг 18, часть А (Z36): утечка на настоящих рядах в окне 29.12.2025 (окно 2023-01-02…2025-12-30; решение собрания LKOH опубликовано 30.12.2025). Прогнозы на date ≤ d не меняются (0) при подмене rv со строк tp > d, признаков и рядов пула, закрытий,
событий набора и фактов, не известных на d; слои Дс и Др и подмена действуют (aktiven_* = 1)."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug18_a as K


def test_utechka_nastoyashchie_ryady_2025_dekabr():
    u = K.utechka_data("2025-12-29")
    assert u["utechka_2025"] == 0.0 and all(u[f"{k}_2025"] == 1.0 for k in ("aktiven_ds", "aktiven_dr", "aktiven_podmena")), u
