"""Р4-RES (толкование (67)): резерв гибрида — F последнего цикла (B0 из `T4/C4/C4_CARD.md`): h5 = HAR-C, h22 = LightGBM `T3c3.F3`; мутант «резерв h22 = HAR-J»."""
import pytest

from models_v2.gl3v.stat import final_rows as FR
from models_v2.gl3v.stat import series as S
from models_v2.gl3v.stat import tek_rows as TR

CARD = """| h | H | X | L | B0 по FIX dev |
|---|---|---|---|---|
| 1 | `T1-FULL-FINAL` + КЛ1, 0,2836 | `T2-FULL` + КЛ2, 0,2850 | `T3c5.F2f`, 0,2781 | L |
| 5 | `T1-C3B-HARC-F` (HAR-C + КЛ1), 0,3708 | `T2U.Kv.r2` + КЛ1, 0,3802 | `US.L4` + КЛ1, 0,3742 | H |
| 22 | `T1-FULL-FINAL`, 0,5363 | `T2U.Kv`, 0,5522 | `T3c3.F3`, 0,5265 | L |
"""


def test_reserve_h22_is_f_of_cycle_4_lightgbm():
    assert TR.reserve(22) == ("T3c3.F3", "KL0", "LightGBM")  # (67): не HAR-J FINAL
    assert TR.reserve(5) == ("T1-C3B-HARC-F", "KL1", "HAR-C")


def test_reserve_is_derived_from_card_not_constant(tmp_path, monkeypatch):
    p = tmp_path / "C4_CARD.md"
    p.write_text(CARD.replace("`T3c3.F3`, 0,5265 | L", "`T3c3.F3`, 0,5265 | H"), encoding="utf-8")  # B0 h22 = H по подложенной карточке
    monkeypatch.setattr(TR.RES, "CARD", p)
    assert TR.reserve(22) == ("T1-FULL-FINAL", "KL0", "HAR-J")  # смена карточки меняет резерв: константы нет


def test_signature_and_frames_h22_full_and_dev(monkeypatch):
    got = []
    monkeypatch.setattr(S, "read_frame", lambda p: got.append(p.name) or [])
    _, sig = FR.hybrid(22, "full")
    assert "резерв = LightGBM" in sig and "HAR-J" not in sig
    assert got == ["T3c3.F3.full.h22.s0.parquet"]  # full-файл версии, не ряд HAR-J
    got.clear()
    _, sig = FR.hybrid(22, "dev")
    assert "резерв = LightGBM" in sig and got == ["T3c3.F3.h22.s0.parquet"]


def test_h5_reserve_is_harc():
    _, sig = FR.hybrid(5, "full")
    assert "резерв = HAR-C" in sig


def test_mutation_reserve_h22_har_j_is_caught(monkeypatch):
    monkeypatch.setattr(TR, "reserve", lambda h: ("T1-FULL-FINAL", "KL0", "HAR-J FINAL") if h == 22 else ("T1-C3B-HARC-F", "KL1", "HAR-C"))
    _, sig = FR.hybrid(22, "full")
    with pytest.raises(AssertionError):
        assert "резерв = LightGBM" in sig  # подпись мутанта «HAR-J» тест роняет
