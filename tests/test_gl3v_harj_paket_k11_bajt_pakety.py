"""Блок 11, Т6: перебор «лишний байт» для K11.Jl15 (строка сравнения) в выходы пакета — таблица, итог, README рядов, csv ряда, потери parquet, `VERSIYA.json`, T3_2.csv, GLAVA3.md; отсутствующий README — код 1.
Вынесено из `test_gl3v_harj_kandidat_paket.py` (там тот же перебор для базовой K14.W62) ради времени прогона файла (хук — 60 с); не убрано."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.harj_gl3 import g3_versiya as GV
from models_v2.gl3v.harj_itog2 import i2_vers_info as VI, i2_versiya as VR

ROOT = Path(__file__).resolve().parents[1]
OLD = VI.OLD_BASE
ROWS = ROOT / "data/regen/gl3v/HARJ/SRAVN_K11"
pytestmark = pytest.mark.skipif(not (ROWS / f"{OLD}.h1.full.parquet").exists(), reason="нет рядов K11.Jl15")


def test_k11_check_ok_and_catches_each_kind_of_tamper(tmp_path):
    built = tmp_path / "pk"
    assert VR.out(OLD, ROWS, built) == 0 and GV.out(OLD, ROWS, built) == 0
    assert VR.check(OLD, ROWS, built) == 0 and GV.check(OLD, ROWS, built) == 0
    for rel, mod in (("PERIOD_CHISLA.csv", VR), ("ITOG.md", VR), ("ryady/README.md", VR), (f"ryady/HARJ_{OLD}_h1.csv", VR), (f"ryady/HARJ_{OLD}_POTERI_full_h5.parquet", VR), ("VERSIYA.json", VR), ("T3_2.csv", GV), ("GLAVA3.md", GV)):
        d = tmp_path / rel.replace("/", "_")
        shutil.copytree(built, d)
        p = d / rel
        p.write_bytes(p.read_bytes() + b" ")  # мутант: один лишний байт
        assert mod.check(OLD, ROWS, d) == 1, rel
    d = tmp_path / "missing"
    shutil.copytree(built, d)
    (d / "ryady" / "README.md").unlink()
    assert VR.check(OLD, ROWS, d) == 1  # нет файла выхода
