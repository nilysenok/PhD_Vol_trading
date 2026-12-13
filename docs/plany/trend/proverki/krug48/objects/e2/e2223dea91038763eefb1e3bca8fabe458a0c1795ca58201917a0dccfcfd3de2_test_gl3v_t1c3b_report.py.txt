"""T1c3b: отчёт C3B — `--check` ничего не пишет, ловит подменённое число и подменённую таблицу; реестр: регистрация до результата (реальные файлы цикла)."""
from __future__ import annotations

import shutil

import pytest

from models_v2.gl3v.t1c3b import cb_report, cb_tables


@pytest.fixture()
def copy(tmp_path, monkeypatch):
    d = tmp_path / "C3B"
    shutil.copytree(cb_tables.DOCS, d)
    monkeypatch.setattr(cb_report, "D", d)
    monkeypatch.setattr(cb_tables, "DOCS", d)
    return d


def snap(d):
    return {p.name: p.read_bytes() for p in d.iterdir()}


def test_check_ok_and_writes_nothing(copy):
    before = snap(copy)
    assert cb_report.check() == []
    assert snap(copy) == before


def test_check_catches_substituted_number_in_report(copy):
    f = copy / "C3B.md"
    f.write_text(f.read_text().replace("0,7621", "0,7021", 1))
    assert any("C3B.md" in b for b in cb_report.check())


def test_check_catches_substituted_table(copy):
    f = copy / "dev_draws.csv"
    lines = f.read_text().splitlines()
    lines[3] = lines[3].replace("-", "", 1)  # знак Δ одной реализации перевёрнут
    f.write_text("\n".join(lines) + "\n")
    assert any("dev_draws.csv" in b for b in cb_report.check())


def test_check_catches_missing_full_when_accepted(copy):
    (copy / "full_m17.csv").unlink()
    assert any("full_m17.csv" in b for b in cb_report.check())


def test_unknown_flag_refused_without_write(copy):
    before = snap(copy)
    assert cb_report.main(["--chek"]) == 2 and snap(copy) == before
