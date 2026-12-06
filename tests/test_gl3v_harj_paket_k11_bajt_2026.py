"""Блок 11, Т6: перебор «лишний байт» для K11.Jl15 в ряды 2026 и таблицы периода (`ryady_2026/*`, `DM_S_BAZOVOJ.csv`, `PERIOD_FILTR_GODA.csv`, `USTOJCH_DO2025.csv`) — каждое изменение даёт `check` = 1.
Вынесено из `test_gl3v_harj_paket_versii.py` (там тот же перебор для базовой и второй клетки) ради времени прогона файла (хук — 60 с); не убрано."""
from __future__ import annotations

from pathlib import Path

import pytest

from models_v2.gl3v.harj_itog2 import i2_ryady26 as R26, i2_vers_info as VI, i2_versiya as VR

ROOT = Path(__file__).resolve().parents[1]
OLD = VI.OLD_BASE
ROWS = ROOT / "data/regen/gl3v/HARJ/SRAVN_K11"
pytestmark = pytest.mark.skipif(not (ROWS / f"{OLD}.h1.full.parquet").exists(), reason="нет рядов K11.Jl15")


def test_k11_check_catches_extra_byte_in_each_2026_and_period_file(tmp_path):
    d = tmp_path / "v"
    assert VR.out(OLD, ROWS, d) == 0
    assert VR.check(OLD, ROWS, d) == 0  # README содержит путь каталога выхода, сверка — на месте сборки
    for rel in (f"ryady_2026/{R26.name(OLD, 1, 'csv')}", "ryady_2026/README.md", "DM_S_BAZOVOJ.csv", "PERIOD_FILTR_GODA.csv", "USTOJCH_DO2025.csv"):
        orig = (d / rel).read_bytes()
        (d / rel).write_bytes(orig + b" ")  # мутант: один лишний байт
        try:
            assert VR.check(OLD, ROWS, d) == 1, rel
        finally:
            (d / rel).write_bytes(orig)
    assert VR.check(OLD, ROWS, d) == 0
