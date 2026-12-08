"""Тесты ссылок описания ИТ-Л4: каждая ссылка [n] текста есть в приложении А, нумерация подряд, `файл:строка` указывает на строку с искомым фрагментом; неоднозначный или пропавший фрагмент — ошибка;
каждый абзац разделов 2–4 несёт ссылку; ссылка ищется по фрагменту (сдвиг строк не ломает)."""
from __future__ import annotations

import re

import pytest
import test_gl3v_xgbtik_st40_helpers as H

from models_v2.gl3v.xgbtik import st40_refs as RF
from models_v2.gl3v.xgbtik.consts import ROOT
from models_v2.gl3v.xgbtik.tabl_refs import Refs

ENTRY = re.compile(r"^- \[(\d+)\] (.+) — `([^`]+):(\d+)`$", re.M)


def split():
    t = H.text()
    i = t.index("\n## Приложение А.")
    j = t.index("\n## Приложение Б.")
    return t[:i], t[i:j]


def test_every_reference_of_the_text_is_in_the_appendix_and_numbering_is_consecutive():
    body, app = split()
    nums = [int(n) for n, *_ in ENTRY.findall(app)]
    assert nums == list(range(1, len(nums) + 1)) and len(nums) > 80
    used = {int(n) for n in re.findall(r"\[(\d+)\]", body)}
    assert used == set(nums), (sorted(used - set(nums)), sorted(set(nums) - used))


def test_numbering_follows_the_first_use_in_the_text():
    body, _ = split()
    first = []
    for n in re.findall(r"\[(\d+)\]", body):
        if int(n) not in first:
            first.append(int(n))
    assert first == sorted(first)


def test_every_appendix_line_points_to_a_line_with_the_fragment():
    _, app = split()
    by_what = {(what, path): frag for path, frag, what in RF.REFS.values()}
    for n, what, path, line in ENTRY.findall(app):
        frag = by_what[(what, path)]
        assert frag in (ROOT / path).read_text(encoding="utf-8").splitlines()[int(line) - 1], (n, path, line)


def test_each_paragraph_of_sections_2_to_4_has_a_reference():
    s = H.section(H.text(), "## 2. Опора: логарифмическая HAR по панели 17 бумаг", "## 5. Результаты")
    ps = H.paragraphs(s)
    assert len(ps) > 15
    for p in ps:
        assert re.search(r"\[\d+\]", p), p[:80]


def test_ambiguous_fragment_is_an_error():
    R = Refs(table={"x": ("models_v2/gl3v/xgbtik/consts.py", "import ", "двусмысленно")})
    with pytest.raises(ValueError, match="найден в"):
        R("x")


def test_vanished_fragment_is_an_error():
    R = Refs(table={"x": ("models_v2/gl3v/xgbtik/consts.py", "ЭТОГО НЕТ В ФАЙЛЕ", "нет")})
    with pytest.raises(ValueError, match="найден в 0"):
        R("x")


def test_line_number_follows_the_fragment_when_file_shifts(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("x = 1\ny = 2\nFRAG = 3\n", encoding="utf-8")
    R = Refs(root=tmp_path, table={"k": ("a.py", "FRAG = 3", "место")})
    R("k")
    assert R.items[0][1] == "a.py:3"
    f.write_text("# новая строка\nx = 1\ny = 2\nFRAG = 3\n", encoding="utf-8")
    R2 = Refs(root=tmp_path, table={"k": ("a.py", "FRAG = 3", "место")})
    R2("k")
    assert R2.items[0][1] == "a.py:4"


def test_all_refs_table_entries_resolve_uniquely_now():
    R = RF.refs()
    for key in RF.REFS:
        R(key)
    assert len(R.items) == len(RF.REFS)
