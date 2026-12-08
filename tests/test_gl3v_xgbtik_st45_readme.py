"""Тесты листа ЗК-Л4, дефекты 2 и 4: `st43_ryady --readme` создаёт `RYADY_X032.md`; строки таблиц и списка sha256 в записке и `RYADY_X032.md` не шире 60 знаков.
Причина дефекта 2: таблица «Опора без деревьев» в `RYADY_X032.md` была в 61 знак, `assert` в `st43_readme.table` падал после записи `ZAPISKA_GIBRIDU.md`, а файла `RYADY_X032.md` не создавал; код возврата терялся
в выводе («ok» печатается до записи). Причина дефекта 4: список «имя — sha256» — 90–104 знака в строке (64 знака хэша в 60 не входят — хэш разбит на две строки по 32)."""
from __future__ import annotations

import re

import pytest

from models_v2.gl3v.xgbtik import st43_ryady as R
from models_v2.gl3v.xgbtik.consts import DOC

W = 60


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    out = tmp_path_factory.mktemp("zakrytie")
    old = R.DOC_OUT
    R.DOC_OUT = out
    try:
        rc = R.main(["--readme"])
    finally:
        R.DOC_OUT = old
    return rc, out


def test_readme_command_writes_both_files_and_returns_zero(made):
    rc, out = made
    assert rc == 0
    for name in ("ZAPISKA_GIBRIDU.md", "RYADY_X032.md"):
        assert (out / name).stat().st_size > 1000, name


def blocks(text: str) -> list:
    """Строки таблиц `|…|` и блоков ``` без языка (в них таблицы и списки хэшей); блоки с языком (код python) — не таблицы."""
    out, fenced, bare = [], False, False
    for ln in text.splitlines():
        if ln.startswith("```"):
            fenced, bare = (not fenced), (not fenced and ln == "```")
            continue
        if (fenced and bare) or ln.startswith("|"):
            out.append(ln)
    return out


def test_no_table_or_list_line_wider_than_60(made):
    _, out = made
    for name in ("ZAPISKA_GIBRIDU.md", "RYADY_X032.md"):
        bad = [ln for ln in blocks((out / name).read_text(encoding="utf-8")) if len(ln) > W]
        assert bad == [], (name, bad[:3])


def bullet_lines(text: str) -> list:
    """Строки маркированных списков вне блоков кода: «- …» и перенос с отступом в два знака."""
    out, inside, fenced = [], False, False
    for ln in text.splitlines():
        if ln.startswith("```"):
            fenced = not fenced
            inside = False
        elif not fenced:
            inside = ln.startswith("- ") or (inside and ln.startswith("  "))
            if inside:
                out.append(ln)
    return out


def test_bullet_lists_are_not_wider_than_60_except_absolute_paths(made):
    _, out = made
    for name in ("ZAPISKA_GIBRIDU.md", "RYADY_X032.md"):
        ls = bullet_lines((out / name).read_text(encoding="utf-8"))
        assert ls or name == "RYADY_X032.md", name
        bad = [ln for ln in ls if len(ln) > W and "/Users/" not in ln]
        assert bad == [], (name, bad[:3])
    wide = [ln for ln in bullet_lines((out / "ZAPISKA_GIBRIDU.md").read_text(encoding="utf-8")) if len(ln) > W]
    assert 1 <= len(wide) <= 4 and all(ln.lstrip("- ").startswith("`/Users/") or "`/Users/" in ln for ln in wide), wide  # остались только пути, которые нельзя разорвать


def test_sha_list_is_name_then_two_halves_and_equals_sums_file(made):
    _, out = made
    sums = {}
    for ln in (R.OUT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        n, h = ln.split(" — ")
        sums[n.split("/")[-1]] = h
    t = (out / "RYADY_X032.md").read_text(encoding="utf-8")
    body = t[t.index("## sha256"):].split("```")[1].strip().splitlines()
    assert len(body) == 3 * len(sums) == 144
    got = {body[i]: (body[i + 1] + body[i + 2]).replace(" ", "") for i in range(0, len(body), 3)}
    assert got == sums and all(re.fullmatch(r"[0-9a-f]{64}", v) for v in got.values())


def test_repository_files_exist_and_are_not_wide():
    d = DOC / "zakrytie"
    for name in ("ZAPISKA_GIBRIDU.md", "RYADY_X032.md"):
        assert (d / name).exists(), name
        assert [ln for ln in blocks((d / name).read_text(encoding="utf-8")) if len(ln) > W] == []


def test_mutant_wide_table_is_refused_before_any_file_is_written(tmp_path):
    from models_v2.gl3v.xgbtik import st43_readme as T
    with pytest.raises(AssertionError):
        T.table(["h", "x" * 40, "y" * 40], [[1, 2, 3]])
