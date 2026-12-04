"""Лист Р, дополнение 04.12 (круг 2): сканер чисел в строках текста генераторов (AST; docstring модуля, класса и функции — не текст отчёта и не проверяются).

В строковой константе ищутся: целые числа ≥ 10 и десятичные числа с двумя и более знаками. Не считаются: даты (31.12.2021), годы, периоды «ДД.ММ», номера разделов и таблиц (`2.6`, `2.8`), числа внутри путей.
Найденное число допустимо только при наличии в `razl_const.TOKENS`; остальное — вписанное число (его надо читать из данных). Запуск: python3 -m models_v2.gl3v.xgbfix.razl_scan
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from . import razl_const as K

HERE = Path(__file__).resolve().parent
MODULES = ("razl_build", "razl_doc", "razl_spec", "razl_run", "razl_core", "razl_data", "razl_files", "razl_facts", "razl_src", "razl_shag1", "razl_sha",
           "tabl28_build", "tabl28_run", "tabl28_how")
NUM = re.compile(r"(?<![\w/.#§:–-])(\d+[,.]\d+|\d{2,})(?![\w/])")
DATE = re.compile(r"\b\d{2}\.\d{2}\.\d{4}\b|\b(?:19|20)\d{2}\b|\b\d{2}\.\d{2}\b")
SECTION = re.compile(r"^\s*#+\s*\d+[а-я]?\.|\bтаблиц\w*\s+2\.\d\b|\bdocx\s+2\.\d\b", re.IGNORECASE)


def docstring_ids(tree: ast.AST) -> set:
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant):
            ids.add(id(n.body[0].value))
    return ids


def literal_numbers(src: str) -> list:
    """[(строка, число, начало текста)] — числа в строковых константах кода `src`, кроме docstring, дат, годов и номеров разделов."""
    tree = ast.parse(src)
    skip, out = docstring_ids(tree), []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip:
            s = SECTION.sub(" ", DATE.sub(" ", n.value))
            out += [(n.lineno, x, n.value[:60]) for x in NUM.findall(s)]
    return out


def unregistered(src: str, tokens: dict | None = None) -> list:
    """Числа в тексте кода, которых нет в реестре `razl_const.TOKENS`."""
    tk = K.ALLOWED if tokens is None else tokens
    return [h for h in literal_numbers(src) if h[1] not in tk]


def scan_all() -> dict:
    return {m: unregistered((HERE / f"{m}.py").read_text(encoding="utf-8")) for m in MODULES}


if __name__ == "__main__":
    for mod, hits in scan_all().items():
        for ln, x, t in hits:
            print(f"{mod}.py:{ln}: {x} — {t!r}")
