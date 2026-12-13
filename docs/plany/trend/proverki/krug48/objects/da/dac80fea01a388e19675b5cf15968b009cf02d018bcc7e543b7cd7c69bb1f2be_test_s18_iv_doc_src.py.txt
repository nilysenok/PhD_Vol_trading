"""S-IV-DOC, тестировщик: ни одно число не вписано в генератор `iv_doc*.py` вручную (классы № 138, 141). AST-сканер + мутант-источник."""
import ast
import re
from pathlib import Path

from models_v2.s18 import iv_eval as E

SRC = sorted((E.ROOT / "models_v2/s18").glob("iv_doc*.py"))
SMALL_F = {0.0, 0.5, 1.0, 0.05, 0.9, 0.1, 1e-12, 1e-10, 100.0}          # пороги разд. 7, масштаб процентов, допуск тождества
BAN_I = {873, 3451, 2198, 1010, 1188, 253}                                # N программы, n окон — только из ключа и таблиц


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
                s = re.sub(r"\d{4}-\d\d-\d\d", "", v)
                bad += ["строка с числом %r" % m for m in re.findall(r"[+-]?\d+[.,]\d{3,}|\b(?:873|3451)\b", s)]
    return bad


def test_generator_files_exist():
    assert SRC, "нет models_v2/s18/iv_doc*.py"


def test_no_hand_typed_numbers_in_generator():
    for p in SRC:
        assert scan(p.read_text(encoding="utf-8")) == [], p.name


def test_scanner_catches_typed_number_mutants():
    base = Path(SRC[0]).read_text(encoding="utf-8")
    assert scan(base + "\nX = 0.4021\n") and scan(base + "\nN = 873\n") and scan(base + '\nS = "Δ +0,4021 %"\n') and scan(base + "\nM = 3451\n")
