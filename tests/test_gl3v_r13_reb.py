"""Р12-R13: проверка REB G6 берёт статусы цели из `COVERAGE/STATUSY.csv`, а не из ручного входа `SVOD/STATUSY.csv` (`REB/RASSL_T19.md`)."""
import csv
import sys
from pathlib import Path

import pytest

GL = Path(__file__).resolve().parents[1] / "docs/otchety/gl3v"
SCRIPTS = str(GL / "REB/scripts")


@pytest.fixture(scope="module")
def sc():
    sys.path.insert(0, SCRIPTS)
    try:
        import svod_check
        yield svod_check
    finally:
        sys.path.remove(SCRIPTS)


def test_source_is_coverage_not_svod(sc):
    assert sc.STATUSY == "COVERAGE/STATUSY.csv"
    code = (GL / "REB/scripts/svod_check.py").read_text(encoding="utf-8").split('"""', 2)[2]
    assert "SVOD/STATUSY" not in code and "COVERAGE/STATUSY" in code


def test_status_words_known_answer_and_unknown_is_error(sc):
    assert sc.printed_status_reached("горизонт завершён, цель достигнута") is True
    assert sc.printed_status_reached("горизонт завершён, цель не достигнута") is False  # «не достигнута» содержит «достигнута»: порядок проверки важен
    with pytest.raises(ValueError):
        sc.printed_status_reached("таргет достигнут")  # слово прежнего входа SVOD: не молча «не достигнута»


def test_coverage_statusy_has_row_for_each_tseli_model_h_and_words_known(sc):
    rows = list(csv.DictReader(open(GL / "COVERAGE/STATUSY.csv", encoding="utf-8", newline="")))
    have = {(r["модель"], int(r["h"])) for r in rows}
    for r in csv.DictReader(open(GL / "SVOD/TSELI.csv", encoding="utf-8", newline="")):
        if r["модель"] in sc.MAP:
            assert (r["модель"], int(r["h"])) in have
    for r in rows:
        if r["модель"] in sc.MAP:
            sc.printed_status_reached(r["статус"])  # без исключения: все слова известны
            assert "основание" in r
