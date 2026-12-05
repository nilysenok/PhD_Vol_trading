"""tabl: фраза о вечерней сессии (X-021 п. 1) — отдельная строка таблицы блока «Состав модели» описания модели, дословно.

Строка: «срез времени признаков | RV и объём дня t с 22.06.2020 включают вечернюю сессию». Проверяется на синтетическом мире (генератор `tabl_run.build`) и на проектном файле
`docs/plany/xgb/tik/tabl/TABL_GIPERPARAMETRY_TIK.md` (собран `tabl_run --write`): строка одна, лежит внутри раздела «Состав модели», а не в сносках и не в другом разделе.
"""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_tabl_helpers as H
from test_gl3v_xgbtik_tabl_helpers import world  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import tabl_cfg

ROW = "| срез времени признаков | RV и объём дня t с 22.06.2020 включают вечернюю сессию |"
MD = "TABL_GIPERPARAMETRY_TIK__T12_15_T2p.md"


def section(text: str, title: str = "## Состав модели") -> str:
    """Текст раздела от заголовка до следующего «## »."""
    assert text.count(title + "\n") == 1
    return text.split(title + "\n", 1)[1].split("\n## ", 1)[0]


def test_row_is_in_sostav_section_exactly_once_verbatim(world):
    md = H.build(world)[MD]
    assert md.count(ROW) == 1 and ROW in section(md).splitlines()
    assert ROW not in section(md, "## Таблица гиперпараметров") and "вечерн" not in md.replace(ROW, "")


def test_row_is_a_table_row_between_inputs_and_retraining(world):
    rows = [r for r in section(H.build(world)[MD]).splitlines() if r.startswith("| ")]
    names = [r.split(" | ")[0][2:] for r in rows]
    assert names.index("срез времени признаков") == names.index("входы деревьев") + 1 and names[names.index("срез времени признаков") + 1] == "переобучение"
    assert all(r.count(" | ") == 1 for r in rows)  # две ячейки: элемент и значение


@pytest.mark.skipif(not (tabl_cfg.OUT / "TABL_GIPERPARAMETRY_TIK.md").exists(), reason="проектный файл не собран")
def test_project_file_has_the_row_in_sostav():
    text = (tabl_cfg.OUT / "TABL_GIPERPARAMETRY_TIK.md").read_text(encoding="utf-8")
    assert text.count(ROW) == 1 and ROW in section(text).splitlines()
