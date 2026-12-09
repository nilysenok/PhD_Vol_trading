"""Круг 17, часть Б: утечка на настоящих рядах в окнах 19.12.2022 (последняя сессия перед гэпом LKOH 20.12.2022) и 29.12.2025. Прогнозы на date ≤ d не меняются (0). Слой Мс в окне 2022 года действует (пересмотры до 28.02.2022), подмена дат пересмотров
там инертна — объявления ≥ d и фиктивный пересмотр лежат за границей 09.03.2022 (0 — правило); в окне 2025 года слой Мс пуст, слои Дс и Др и подмена фактов действуют."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug17_a as A, krug17_b as B, pravila_ms as PM


def test_utechka_nastoyashchie_ryady_2022_podmena_peresmotrov_za_granicej_inertna():
    u = A.utechka_data("2022-12-19", PM.zagruzit())
    assert u["utechka_2022"] == 0.0 and u["aktiven_ms_2022"] == 1.0  # слой Мс в окне действует (пересмотры 2020 — 02.2022)
    assert u["aktiven_podmena_ms_2022"] == 0.0  # объявления ≥ d и фиктивный пересмотр лежат за границей 09.03.2022 — в ячейку не входят
    assert all(u[f"{k}_2022"] == 1.0 for k in ("aktiven_ds", "aktiven_dr", "aktiven_podmena")) and B.utechka_ok(u)


def test_utechka_nastoyashchie_ryady_2025_ms_pust():
    u = A.utechka_data("2025-12-29", PM.zagruzit())
    assert u["utechka_2025"] == 0.0 and u["aktiven_ms_2025"] == 0.0 and u["aktiven_podmena_ms_2025"] == 0.0  # в окне 2025 года пересмотров индекса нет
    assert u["aktiven_ds_2025"] == u["aktiven_dr_2025"] == u["aktiven_podmena_2025"] == 1.0 and B.utechka_ok(u)
