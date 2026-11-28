"""Первоначальные числа рисунков: строки скриптов диссертации из `DISS/ISHODNYE.csv` (только чтение). Выражения считаются безопасно (AST)."""
from __future__ import annotations

import ast
import csv
import operator
import re

from . import spec

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def safe_eval(expr: str) -> float:
    """Арифметика из чисел и + − × ÷ скобок; всё остальное — ValueError."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError(f"недопустимое выражение: {expr!r}")
    return ev(ast.parse(expr.strip(), mode="eval"))


def _list(text: str) -> list:
    """Содержимое первой пары [ ... ] строки скрипта -> числа (элементы через запятую вне скобок)."""
    m = re.search(r"\[(.*?)\](?=\s*,|\s*$|\s*#)", text)
    if not m:
        raise ValueError(f"нет списка: {text[:60]!r}")
    return [safe_eval(p) for p in m.group(1).split(",")]


def _dict(text: str) -> dict:
    return {spec.RENAME.get(k, k): float(v) for k, v in re.findall(r"'([^']+)':\s*(-?\d+(?:\.\d+)?)", text)}


def _rows(path=None) -> list:
    with open(path or spec.ISHODNYE, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["таблица"].startswith("Рисунок 3.")]


def load(path=None) -> dict:
    """{'3.1': {'H=1': {'HAR-J': v, 'GJR-GARCH': v}}, '3.5': {класс: {1: v, 5: v, 22: v}}, '3.6': {модель: {h: v}},
    '3.7': {модель: {год: v}} ...}; ключи моделей — имена проекта. Рисунок 3.4 повторяет 3.1–3.3 (те же строки скрипта)."""
    out: dict = {}
    for r in _rows(path):
        num, txt = r["таблица"].replace("Рисунок ", ""), r["значение"]
        key = r["строка"] if num == "3.5" else spec.RENAME.get(r["строка"], r["строка"])  # классы 3.5 — как в скрипте
        if num in ("3.1", "3.2", "3.3", "3.4"):
            out.setdefault(num, {})[key] = _dict(txt)
        elif num in ("3.5", "3.6"):
            out.setdefault(num, {})[key] = dict(zip(spec.HS, _list(txt)))
        else:
            out.setdefault(num, {})[key] = dict(zip(spec.YEARS, _list(txt.split(":", 1)[1])))
    return out
