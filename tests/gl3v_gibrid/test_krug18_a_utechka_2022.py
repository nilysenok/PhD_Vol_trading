"""Круг 18, часть А (Z36): утечка на настоящих рядах в окне 19.12.2022 (последняя сессия перед гэпом LKOH 20.12.2022; окно 2020-01-02…2023-03-31). Прогнозы на date ≤ d не меняются (0) при подмене rv со строк tp > d, признаков и рядов пула, закрытий,
событий набора и фактов, не известных на d; в окне действуют решения четвёртого прохода (PHOR 2022-12-19 — решение опубликовано 16.12.2022), слои Дс и Др и подмена (aktiven_* = 1)."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug18_a as K


def test_utechka_nastoyashchie_ryady_2022_pered_gepom_lkoh():
    u = K.utechka_data("2022-12-19")
    assert u["utechka_2022"] == 0.0 and all(u[f"{k}_2022"] == 1.0 for k in ("aktiven_ds", "aktiven_dr", "aktiven_podmena")), u
