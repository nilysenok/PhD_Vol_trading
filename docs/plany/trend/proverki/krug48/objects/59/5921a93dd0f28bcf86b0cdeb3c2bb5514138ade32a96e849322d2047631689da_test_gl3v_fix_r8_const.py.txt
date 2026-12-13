"""Р7-T8, гейт G3: тесты, привязанные к выпуску, читают ожидания из манифеста, а не из констант выпуска R7 (класс № 224 (г)).

Сканер: в строковых литералах и числах кода тестов списка `MANIFEST_DRIVEN` нет id канала R7 (`T4C7H5`, `.ANC.`, `T4C4K.F`) и чисел итогов R7 канала (0,6166; 0,3689; 0,6106) — всё это читается из блока `hybrid`
манифеста (`gl3v_fixt8_lib`). Мутант «константа вместо манифеста»: в синтетическом тесте ожидание вписано числом — сканер его находит, а ожидание из манифеста при подмене манифеста меняется,
то есть константа расходится с ним (известный ответ). Тесты закрытых циклов (C4: `t2019_hyb_calc`, `tab3_hyb`; генераторы на выходах R7) в список не входят: они сверяют закрытый ряд, а не канал выпуска.
"""
from __future__ import annotations

import ast
import copy
from pathlib import Path

import gl3v_fixt8_lib as L8
import pytest
import test_gl3v_fixt_lib as FL

T = Path(__file__).resolve().parent
MANIFEST_DRIVEN = ("test_gl3v_fix_h.py", "test_gl3v_def7_fix_h.py", "test_gl3v_stat_res.py", "test_gl3v_stat_d1.py", "test_gl3v_cov_status.py", "test_gl3v_cov_final.py",
                   "test_gl3v_stat_final_rows.py", "test_gl3v_svod_src.py", "test_gl3v_fixt_manifest.py", "test_gl3v_stat_gen.py", "test_gl3v_svod_povtor.py", "test_gl3v_tab3_dm.py")
R7_IDS = ("T4C7H5", ".ANC.")  # id и ряд канала R7; `T4C4K` — закрытый цикл 4 (h1 выпуска R7 без блока), его допускают ветки «блока нет»
R7_NUMBERS = (0.6166, 0.3689, 0.6106)  # итоги канала R7 (h5 ANC, h1 D1, резерв HAR-C): число канала — из блока


def literals(src: str) -> list:
    """Строковые и числовые литералы кода, кроме docstring и комментариев (их ast не содержит)."""
    tree = ast.parse(src)
    doc = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr)
           and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str)}
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and id(n) not in doc and isinstance(n.value, (str, float))]


def r7_constants(src: str) -> list:
    lit = literals(src)
    return [x for x in lit if isinstance(x, str) and any(t in x for t in R7_IDS)] + [x for x in lit if isinstance(x, float) and any(abs(x - v) < 1e-9 for v in R7_NUMBERS)]


@pytest.mark.parametrize("name", MANIFEST_DRIVEN)
def test_manifest_driven_tests_do_not_pin_the_r7_channel(name):
    assert r7_constants((T / name).read_text(encoding="utf-8")) == [], name


def test_scanner_catches_constants_in_literals_and_ignores_docstrings_and_comments():
    assert r7_constants('x = "T4C7H5.ANC.full_h5"\n') and r7_constants("assert m == 0.6166\n") and r7_constants("p = 'a/T4C4K.F' + '.ANC.'\n")
    assert r7_constants('"""T4C7H5 в docstring"""\n# T4C7H5.ANC в комментарии\nx = 1\n') == []
    assert r7_constants("def f():\n    '''0.6166 в docstring'''\n    return 0.5\n") == []


def test_mutant_constant_instead_of_manifest_diverges_from_the_manifest_expectation():
    """Известный ответ: тест, ожидающий число канала из манифеста, при подмене числа в манифесте меняет ожидание; зашитая константа — нет, и поэтому расходится с манифестом (мутант пойман)."""
    pinned = 0.6166  # мутант: константа выпуска вписана в тест
    for h in FL.HS:
        b = L8.hybrid(h)
        if b is None:
            continue
        doc = copy.deepcopy(FL.load(h))
        doc["hybrid"]["numbers"]["m17_full"] += 0.01  # выпуск переписан: число канала другое
        want_from_manifest = L8.hybrid(h, doc)["numbers"]["m17_full"]
        assert want_from_manifest != b["numbers"]["m17_full"]  # ожидание из манифеста следует за выпуском
        assert pinned != want_from_manifest  # зашитая константа за ним не следует
        assert L8.block_problems(h, L8.hybrid(h, doc), versions=doc["versions"])  # а проверяльщик блока красный: число расходится с рядом
