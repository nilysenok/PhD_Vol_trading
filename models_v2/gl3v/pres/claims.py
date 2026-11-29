"""Правила формулировок слайдов (решения владельца, толкования (47), (66)) и сканер «число вписано в генератор»."""
from __future__ import annotations

import ast
import re
from pathlib import Path

LATE_H = re.compile(r"\bh\s?(5|22)\b|H = (5|22)")
BARE_H1 = re.compile(r"H1(?![.\d])")
ACHIEVE = re.compile(r"(?<!не )(достиг|превзош|превосход)")
OTHER_H = re.compile(r"\bH[2-5]\b")
NUM_LITERAL = re.compile(r"\d[.,]\d{2,}|\d\s?%")


def strip_original(text: str) -> str:
    """Убрать раздел «Первоначальное утверждение» (там цитаты старого слайда, их правила не касаются)."""
    out, skip = [], False
    for ln in text.splitlines():
        if ln.startswith("## "):
            skip = ln.startswith("## Первоначальное")
        if not skip:
            out.append(ln)
    return "\n".join(out)


def check_text(text: str) -> list[str]:
    """Нарушения правил подписи в тексте слайда (пусто — чисто)."""
    bad = []
    for i, ln in enumerate(strip_original(text).splitlines(), 1):
        low = ln.lower()
        if BARE_H1.search(ln) and "подтвержд" in low and "не подтвержд" not in low and "недостаточно" not in low:
            bad.append(f"{i}: H1 подана как подтверждённая (66): {ln[:90]}")
        if "гибрид" in low and LATE_H.search(ln):
            only5 = not re.search(r"\bh\s?22\b|H = 22", ln)  # h5 с выпуска FIX R7: гибрид — C7 ANC (109); подпись «C7 ANC» вместо «резерв»
            if "резерв" not in low and not (only5 and "c7 anc" in low):
                bad.append(f"{i}: гибрид h5/h22 без слова «резерв» (47): {ln[:90]}")
            if ACHIEVE.search(low):
                bad.append(f"{i}: резерв подан как достижение гибрида (47): {ln[:90]}")
        if re.search(r"заверш[её]н", low) and "не объявл" not in low and "не заверш" not in low:
            bad.append(f"{i}: объявлено завершение проекта: {ln[:90]}")
        if OTHER_H.search(ln) and "подтвержд" in low and "не " not in low and "требу" not in low:
            bad.append(f"{i}: H2–H5 названа подтверждённой без пересчёта главы 4: {ln[:90]}")
    return bad


def scan_numbers(source: str) -> list[str]:
    """Числа, вписанные в код генератора: float-константы, десятичные дроби и проценты внутри строк. Целые и идентификаторы таблиц допустимы."""
    bad = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                bad.append(f"строка {node.lineno}: float {node.value}")
            elif isinstance(node.value, str) and NUM_LITERAL.search(node.value):
                bad.append(f"строка {node.lineno}: число в строке «{node.value[:40]}»")
    return bad


def scan_dir(pkg: Path) -> dict[str, list[str]]:
    return {p.name: r for p in sorted(pkg.glob("*.py")) if (r := scan_numbers(p.read_text(encoding="utf-8")))}
