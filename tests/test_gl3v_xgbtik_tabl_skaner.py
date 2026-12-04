"""tabl: сканер исходников генератора — в `tabl_*.py` нет чисел результатов (вписанных в текст) — и проверка на реальной версии.

Правило: в коде генератора (кроме `tabl_cfg.py`, где лежат настройки представления) допустимы только технические числа 0, 1, 2 (индексы, шаги); в строках (кроме docstring)
нет чисел из двух и более цифр. Значения параметров, счётчики, число бумаг, якорей, точек сетки берутся из ячеек, `consts` и файлов сетки.
Мутанты: число (500) вместо границы диапазона; строка с числом результата; число в формате.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import test_gl3v_xgbtik_helpers as HH

PKG = Path(__file__).resolve().parents[1] / "models_v2/gl3v/xgbtik"
ALLOWED = {0, 1, 2}
EXEMPT = {"tabl_cfg.py"}


def violations(path: Path) -> list:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    out = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Constant) or id(n) in docs:
            continue
        if isinstance(n.value, (int, float)) and not isinstance(n.value, bool) and abs(n.value) not in ALLOWED:
            out.append((path.name, n.lineno, n.value))
        if isinstance(n.value, str) and re.search(r"(?<![\w.])\d{2,}(?![\w])", n.value):  # имена ступеней (T13, T6_14) — не числа результатов
            out.append((path.name, n.lineno, n.value))
    return out


def scan(pkg_dir: Path) -> list:
    return [v for p in sorted(pkg_dir.glob("tabl_*.py")) if p.name not in EXEMPT for v in violations(p)]


def test_generator_sources_have_no_result_numbers():
    assert scan(PKG) == []


def test_scanner_catches_numeric_literal_in_generator(tmp_path):
    pkg = HH.mutant(tmp_path, "tabl_md.py", 'lo = RANGES["n_estimators"][0]', "lo = 500")
    assert any(v[2] == 500 for v in scan(Path(pkg.__file__).parent))


def test_scanner_catches_number_in_string(tmp_path):
    pkg = HH.mutant(tmp_path, "tabl_md.py", '["калибровка", "нет"]', '["калибровка", "нет (27 из 27)"]')
    assert any(v[0] == "tabl_md.py" and "27" in str(v[2]) for v in scan(Path(pkg.__file__).parent))


def test_scanner_catches_float_in_other_module(tmp_path):
    pkg = HH.mutant(tmp_path, "tabl_gp.py", "top = max(cnt.values())", "top = max(cnt.values()) + 0.25")
    assert any(v[2] == 0.25 for v in scan(Path(pkg.__file__).parent))


def test_scanner_exempts_only_config_file(tmp_path):
    pkg = HH.mutant(tmp_path, "tabl_cfg.py", "COEF_YEARS = (2019, 2025)", "COEF_YEARS = (2019, 2025, 2030)")
    assert scan(Path(pkg.__file__).parent) == []  # настройки представления — в разрешённом файле
