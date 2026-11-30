"""Р4-PRES: структура слайдов, допустимые статусы, ячейки-источники у каждого числа; файлы на диске существуют."""
from __future__ import annotations

import re
from pathlib import Path

import gl3v_fixt8_lib as L8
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
    assert "требует обновления главы 4" in idx and "каналы выпуска FIX" in idx and "(114)" in idx  # с R8 резерва по (47) нет, каналы — блок `hybrid` манифеста; номер выпуска в индексе не зашит (R9)
    assert {int(n) for n in re.findall(r"FIX R(\d+)", idx)} <= {L8.release(1)}  # если номер выпуска назван — это действующий
    assert "FINAL_ZH5.csv" in idx and "резерв" not in idx  # id каналов индекс не перечисляет (они в блоке манифеста и в подписи слайдов — `test_gl3v_pres_claims::test_channel_labels_are_in_slides_with_hybrid_numbers`)


@pytest.mark.xfail(strict=True, reason="дефект кода: подпись «выпуска FIX R8» зашита литералом в pres/s_oth.py (26, 134), s_text.py (26), s_res.py (31); на R9 слайды 3, 7, 14, 25 называют R8 при каналах цикла 9 — RED_R9.md, Б-T11-1")
def test_slides_name_only_the_live_fix_release(rendered):
    """Номер выпуска FIX в тексте слайдов (если назван) — действующий; каналы h5 и h22 принадлежат R9, а слайды не должны называть их каналами R8."""
    named = {(name, int(n)) for name, t in rendered.items() for n in re.findall(r"FIX R(\d+)", t)}
    assert {n for _, n in named} <= {L8.release(1)}, sorted(named)


def test_written_files_exist_on_disk():
    for n, _ in build.SLIDES:
        assert (PRES / f"SLAJD_{n}.md").exists()
    assert (PRES / build.SNAP_NAME).exists() and (PRES / "PRES_INDEX.md").exists()
