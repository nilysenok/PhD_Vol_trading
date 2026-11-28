"""Охранные проверки генератора: числа не вписаны в код (мутант «число вписано в генератор»)."""
from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parent
EXEMPT = {"spec.py"}  # цели п. 11.6 и масштаб — объявленные константы с источником
SMALL = re.compile(r"\d[.,]\d{3,}")


def scan_source(src: str, name: str = "<src>") -> list:
    """Сообщения о числовых константах с тремя и более знаками после запятой (float-литералы и числа в строках) — признак вписанных результатов."""
    bad = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Constant):
            if isinstance(n.value, float) and SMALL.search(repr(n.value)) and "e" not in repr(n.value):
                bad.append(f"{name}:{n.lineno}: число {n.value!r} вписано в код")
            elif isinstance(n.value, str) and SMALL.search(n.value):
                bad.append(f"{name}:{n.lineno}: число в строке {n.value[:40]!r} вписано в код")
    return bad


def scan_package() -> list:
    out = []
    for p in sorted(PKG.glob("*.py")):
        if p.name not in EXEMPT:
            out += scan_source(p.read_text(encoding="utf-8"), p.name)
    return out
