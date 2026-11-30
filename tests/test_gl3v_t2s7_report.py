"""T2S7: отчёты S7_DEV/S7_FULL — генератор, `--check` только читает, подмена числа ловится, sha кода — из записи расчёта (№ 230 а), закрытый отчёт не зависит от чужих записей реестра (№ 178/215), числа не вписаны в генератор (№ 125)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s7 import report, spec as S

SCOPES = ("dev", "full")


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    """Копия боевого реестра: чтение и запись только в неё."""
    p = tmp_path / "R.csv"
    shutil.copy(reestr.REESTR, p)
    read0, reg0 = reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


@pytest.mark.parametrize("scope", SCOPES)
def test_check_reads_only_and_equals_rebuild(scope):
    before = {s: sha(report.PATH[s]) for s in SCOPES}
    assert report.main(["--check", scope]) == 0
    assert {s: sha(report.PATH[s]) for s in SCOPES} == before


def test_unknown_flags_refuse_without_write():
    before = {s: sha(report.PATH[s]) for s in SCOPES}
    for a in (["--help"], ["--chek", "dev"], ["--write"], ["--write", "x"], []):
        assert report.main(a) == 2
    assert {s: sha(report.PATH[s]) for s in SCOPES} == before


@pytest.mark.parametrize("scope", SCOPES)
def test_substituted_number_in_report_is_caught(scope, tmp_path, monkeypatch):
    p = tmp_path / "r.md"
    text = report.PATH[scope].read_text()
    m = re.search(r"\d\.\d{4}", text) or re.search(r"цель 1\.100", text)
    p.write_text(text[:m.end() - 1] + str((int(text[m.end() - 1]) + 1) % 10) + text[m.end():])
    monkeypatch.setitem(report.PATH, scope, p)
    assert report.main(["--check", scope]) == 1


def test_check_independent_of_other_teams_registry_rows(tmpreg):
    """Класс № 178/215: строки реестра чужих этапов отчёт закрытого этапа не меняют."""
    assert all(report.main(["--check", s]) == 0 for s in SCOPES)
    reestr.register("T9S9.X", "T9", "S9", "dev", "c" * 64, "p" * 64, "чужая запись", h=22)
    reestr.register("T2S8.Z", "T2", "S8", "dev", "c" * 64, "p" * 64, "соседний этап", h=22)
    assert all(report.main(["--check", s]) == 0 for s in SCOPES)


def test_code_line_comes_from_registry_record_not_current_code(tmpreg, monkeypatch):
    """№ 230 а: sha кода расчёта в отчёте — из записи реестра; смена текущего кода его не меняет."""
    line = report.code_line()
    assert "`E80` " in line and "`E120` " in line and "`CARD`" not in line
    monkeypatch.setattr(type(S.C), "code_sha", lambda self: "z" * 64)
    assert report.code_line() == line
    rows = {r["id"]: r for r in reestr.read() if r["kind"] == "reg"}
    assert rows["T2S7.E80"]["code_sha"][:10] in line


def test_report_numbers_match_decision_and_tables():
    dev = report.PATH["dev"].read_text()
    for v in json.loads(S.C.decisions.read_text())["decisions"]:
        assert f"{v['A']['gain_pct']:+.3f}" in dev, v["id"]
    assert "full не считался" in report.PATH["full"].read_text()


def test_no_manual_numbers_in_generator():
    """Числа отчётов — из таблиц и реестра: в генераторе нет вписанных значений М17 (№ 125)."""
    src = open(report.__file__).read()
    assert not re.findall(r"\b[01]\.\d{4}\b", re.sub(r"\{[^}]*\}", "", src))
