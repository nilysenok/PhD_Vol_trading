"""Круг 19, части А и Б (Z42): утечка на настоящих рядах в окне 15.05.2025 (окно 2023-01-02…2025-12-30; в окне расширенный набор Др отличается от прежнего: PHOR 2024–2025 — изменённые, перенесённая и отклонённая рекомендации): прогноз на строках date ≤ d не меняется (0)
при подмене входов, не известных на d (см. `test_krug19_ab_utechka_2019`); `aktiven_nov` = 1 — слагаемое нового набора действует на проверяемых строках."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug19_ab as K


def test_utechka_nastoyashchie_ryady_2025_rasshirennyj_nabor_dejstvuet():
    u = K.utechka_data("2025-05-15")
    assert u["utechka_2025"] == 0.0 and all(u[f"aktiven_{k}_2025"] == 1.0 for k in ("ds", "dr", "podmena", "nov")), u
