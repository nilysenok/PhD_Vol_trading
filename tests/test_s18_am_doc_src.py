"""S-AM-DOC, тестировщик: ни одно число не вписано в генератор `am_doc*.py` вручную (классы № 138, 141, 151, 183). AST-сканер + мутант-источник."""
import ast
import re
from pathlib import Path

from tests import s18_am_doc_helpers as H

SRC = sorted((H.ROOT / "models_v2/s18").glob("am_doc*.py"))
SMALL_F = {0.0, 0.5, 1.0, 0.05, 0.9, 0.1, 0.15, 1e-12, 1e-10, 100.0}     # пороги разд. 7, масштаб процентов, допуск
BAN_I = {873, 3451, 2198, 3124, 2271, 34, 8}                              # N программы, окна, даты 2022, повторы — только из ключей и таблиц
DOC = re.compile(r"[+-]?\d+[.,]\d{2,}|\b(?:873|3451|2198|3124)\b|97d6fff2")


def scan(src: str) -> list:
    bad = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Constant):
            v = n.value
            if isinstance(v, float) and v not in SMALL_F:
                bad.append("float %r" % v)
            elif isinstance(v, int) and not isinstance(v, bool) and v in BAN_I:
                bad.append("int %r" % v)
            elif isinstance(v, str):
                s = re.sub(r"\d{4}-\d\d-\d\d|\d\d:\d\d(:\d\d)?", "", v)
                bad += ["строка с числом %r" % m for m in DOC.findall(s)]
    return bad


def test_generator_exists():
    assert SRC, "нет models_v2/s18/am_doc*.py"


def test_no_hand_typed_numbers_in_generator():
    for p in SRC:
        assert scan(p.read_text(encoding="utf-8")) == [], p.name


def test_scanner_catches_typed_number_mutants():
    base = Path(SRC[0]).read_text(encoding="utf-8")
    for m in ("\nX = 0.1371\n", "\nN = 873\n", '\nS = "share_s 0,1371"\n', "\nM = 3451\n", '\nT = "N 873 / 3451"\n', "\nQ = 0.2326\n"):
        assert scan(base + m), m


def test_generator_reads_tables_not_literals():
    txt = "\n".join(p.read_text(encoding="utf-8") for p in SRC)
    assert "S_AM_SYN" in txt and "S.AM.SYN" in txt and "S.AM.registered" in txt
