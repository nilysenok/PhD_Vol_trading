"""S-TA-DOC, тестировщик: ни одно число не вписано в генератор `ta_doc*.py` вручную (классы № 138, 141, 151, 183). AST-сканер + мутант-источник."""
import ast
import re
from pathlib import Path

from tests import s18_ta_doc_helpers as H

SRC = sorted((H.ROOT / "models_v2/s18").glob("ta_doc*.py"))
SMALL_F = {0.0, 0.5, 1.0, 0.05, 0.9, 0.1, 0.15, 1e-12, 1e-10, 1e-9, 100.0, 0.415}   # пороги разд. 6, масштаб процентов, допуск
BAN_I = {877, 3459, 873, 3451, 2198, 22, 10000}                              # N Холма, длина D_M, K обрезки, B — только из ключей и таблиц
TEXT_OK = {"0,05", "0,15", "0,01", "0,02", "0.01", "0.02", "0.05", "0,415", "0,50", "1,00"}   # пороги разд. 6 и сетка α в текстах
DOC = re.compile(r"[+-]?\d+[.,]\d{2,}|\b(?:877|3459|2198|873|3451)\b|97d6fff2")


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
                bad += ["строка с числом %r" % m for m in DOC.findall(s) if m not in TEXT_OK]
    return bad


def test_generator_exists():
    assert SRC, "нет models_v2/s18/ta_doc*.py"


def test_no_hand_typed_numbers_in_generator():
    for p in SRC:
        assert scan(p.read_text(encoding="utf-8")) == [], p.name


def test_scanner_catches_typed_number_mutants():
    base = Path(SRC[0]).read_text(encoding="utf-8")
    for m in ("\nX = 0.0485\n", "\nN = 877\n", '\nS = "Δ к S-RCK +0,0485"\n', "\nM = 3459\n", '\nT = "N 877 / 3459"\n', "\nQ = 0.2151\n", "\nK = 2198\n"):
        assert scan(base + m), m


def test_generator_reads_tables_not_literals():
    txt = "\n".join(p.read_text(encoding="utf-8") for p in SRC)
    assert "S_TA_DEC" in txt and "S_TA_STATS" in txt and "S.TA.eval" in txt and "AMD_REPORT" in txt


def test_generator_gets_verdict_from_rule_not_from_table_text():
    """«лучше / подтверждено» — по Δ и p кодом разд. 6.5, а не копией ячейки `verdict` (иначе согласованная подмена ячейки проходит, № 182 б)."""
    txt = "\n".join(p.read_text(encoding="utf-8") for p in SRC)
    assert "подтверждено" in txt and ("p_spa" in txt or "p_holm" in txt)
