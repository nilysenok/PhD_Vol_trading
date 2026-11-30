"""Р4-PRES: структура слайдов, допустимые статусы, ячейки-источники у каждого числа; файлы на диске существуют."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from models_v2.gl3v.pres import build
from models_v2.gl3v.pres.slide import STATUSES
from models_v2.gl3v.pres.src import Src

PRES = Path(__file__).resolve().parents[1] / "docs/otchety/gl3v/PRES"
SECTIONS = ["## Первоначальное утверждение", "## Новые числа", "## Предлагаемая формулировка", "## Оговорки"]


@pytest.fixture(scope="module")
def rendered():
    return build.render_all(Src())


@pytest.mark.parametrize("num", [n for n, _ in build.SLIDES])
def test_slide_structure(rendered, num):
    t = rendered[f"SLAJD_{num}.md"]
    assert t.startswith(f"# Слайд {num} — ")
    pos = [t.index(s) for s in SECTIONS]
    assert pos == sorted(pos)
    status = re.search(r"Статус: \*\*(.+?)\*\*", t).group(1)
    assert status in STATUSES


def test_cell_rows_have_source_reference(rendered):
    for name, t in rendered.items():
        if not name.startswith("SLAJD_"):
            continue
        part = t.split("## Новые числа")[1].split("## Предлагаемая формулировка")[0]
        for ln in part.splitlines():
            if ln.startswith("| ") and not ln.startswith(("| величина", "| ---")) and ln.count("|") == 4:
                assert ln.split("|")[3].strip(), f"{name}: нет ячейки-источника: {ln[:60]}"


def test_index_lists_all_slides_and_dependency_note(rendered):
    idx = rendered["PRES_INDEX.md"]
    for n, _ in build.SLIDES:
        assert f"SLAJD_{n}.md" in idx
    assert "требует обновления главы 4" in idx and "FIX R8" in idx and "(114)" in idx  # R8: резерва по (47) нет, каналы — блок `hybrid` манифеста
    assert all(f"T4C8H{h}.F" in idx for h in (1, 5, 22)) and "FINAL_ZH5.csv" in idx and "резерв" not in idx


def test_written_files_exist_on_disk():
    for n, _ in build.SLIDES:
        assert (PRES / f"SLAJD_{n}.md").exists()
    assert (PRES / build.SNAP_NAME).exists() and (PRES / "PRES_INDEX.md").exists()
