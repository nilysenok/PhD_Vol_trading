"""Тесты листа ЗК-Л4, дефект 3: число файлов и таблица состава в `MANIFEST_X026.md` берутся из самого манифеста (`MANIFEST_X026.csv`).
Причина: описание писалось руками (21919), а `ryady_x032/` добавил 49 файлов — манифест пересобрали, текст нет; `--check` текст не сверял."""
from __future__ import annotations

import re

import pytest

from models_v2.gl3v.xgbtik import st41_manifest as M

MD = M.OUT.with_suffix(".md")

ROWS = [("cells/a", 10, "a" * 64), ("cells/b", 5, "b" * 64), ("ostatki/c", 7, "c" * 64), ("opora_k14/d", 1, "d" * 64), ("gains/e", 2, "e" * 64), ("matrica_234.parquet", 3, "f" * 64),
        ("ryady_x026/g", 4, "1" * 64), ("ryady_x032/h", 6, "2" * 64), ("period2/i", 8, "3" * 64)]


def test_md_count_and_table_equal_manifest_in_repository():
    rows, t = M.read_csv(), MD.read_text(encoding="utf-8")
    assert re.search(rf"`, {len(rows)} файлов\.", t), len(rows)
    table = re.findall(r"^\| (.+?) \| (\d+) \| (\d+) \|$", t, re.M)
    assert sum(int(n) for _, n, _ in table) == len(rows) and sum(int(b) for *_, b in table) == sum(r[1] for r in rows)
    assert any("ryady_x032" in name and n == "49" for name, n, _ in table)


def test_render_takes_numbers_from_rows_not_from_text():
    old = "Файл: `M.csv`: `path;size;sha256`, пути от `data/regen/gl3v/XGBTIK/`, 5 файлов.\n\n| часть | файлов | байт |\n|---|---|---|\n| `cells/` пять ступеней | 1 | 1 |\n\nдальше\n"
    new = M.render_md(old, ROWS)
    assert "`, 9 файлов." in new and new.endswith("дальше\n")
    assert "| `cells/` пять ступеней | 2 | 15 |" in new and "| `ryady_x032/` (версия и опора без деревьев, X-032) | 1 | 6 |" in new
    assert M.render_md(new, ROWS) == new  # повторная сборка не меняет


def test_file_outside_known_parts_is_refused():
    with pytest.raises(M.ManifestError):
        M.render_md("`, 1 файлов.\n\n| часть | файлов | байт |\n|---|---|---|\n| x | 1 | 1 |\n\n", ROWS + [("unknown/z", 1, "z" * 64)])


def test_check_catches_stale_count_in_md(tmp_path):
    out = tmp_path / "M.csv"
    M.write_csv(ROWS, out)
    good = "`, 9 файлов.\n\n| часть | файлов | байт |\n|---|---|---|\n| x | 1 | 1 |\n\n"
    out.with_suffix(".md").write_text(M.render_md(good, ROWS), encoding="utf-8")
    assert M.md_problems(out) == []
    out.with_suffix(".md").write_text(M.render_md(good, ROWS).replace("9 файлов", "8 файлов"), encoding="utf-8")
    assert len(M.md_problems(out)) == 1
    assert M.md_problems(tmp_path / "net.csv") == []  # нет md рядом — нечего сверять
