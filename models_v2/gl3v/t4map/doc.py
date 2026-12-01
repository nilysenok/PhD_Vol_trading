"""Р11-MAP: сборщик текста отчёта с учётом источников чисел и сканер «чисел, вписанных руками».

Число из таблицы входит в текст только через `Doc.n(x, "файл: столбец", fmt)`: оно помечается невидимыми маркерами и записывается в реестр
с источником. `Doc.marked` хранит текст с маркерами, `Doc.text` — без. Сканер `free_numbers` убирает помеченные числа и ищет в остатке
десятичные числа и целые от 100 (кроме годов 2014–2026, дат и номеров вида `Ж-325`, `№ 160`): остаток ≠ пусто — число вписано руками.
"""
from __future__ import annotations

import re

MARK = "⁣"
_DATE = re.compile(r"\d{4}-\d{2}(-\d{2})?")
_ID = re.compile(r"(?:Ж-|№ ?)\d+|\(\d+\)|[A-Za-zА-Яа-я_]\d+(?![.,]\d)")
_NUM = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)+|(?<![\w.,])\d{3,}(?![\w])")
_YEAR = re.compile(r"20(1[4-9]|2[0-6])")


class Doc:
    def __init__(self):
        self.parts, self.reg = [], []

    def n(self, x, src: str, fmt: str = "{:+.2f}") -> str:
        """Число из таблицы: десятичная запятая; `src` — «файл: столбец» (обязателен)."""
        if not src or ":" not in src:
            raise ValueError("число без источника (файл: столбец)")
        s = fmt.format(x).replace(".", ",").replace("-", "−")
        self.reg.append((s, src))
        return f"{MARK}{s}{MARK}"

    def lit(self, s: str, src: str) -> str:
        """Идентификатор (sha, имя файла), не число: помечается как взятый из источника."""
        if not src or ":" not in src:
            raise ValueError("литерал без источника (файл: поле)")
        self.reg.append((s, src))
        return f"{MARK}{s}{MARK}"

    def add(self, *lines: str) -> None:
        self.parts.extend(lines)

    @property
    def marked(self) -> str:
        return "\n".join(self.parts) + "\n"

    @property
    def text(self) -> str:
        return self.marked.replace(MARK, "")


def strip_marked(marked: str) -> str:
    """Текст без помеченных чисел (на их месте — пробел)."""
    return re.sub(f"{MARK}.*?{MARK}", " ", marked)


def free_numbers(text: str) -> list:
    """Числа текста, не помеченные как взятые из таблицы (годы, даты и номера вида `Ж-325` не считаются)."""
    t = _DATE.sub(" ", text)
    t = _ID.sub(" ", t)
    t = _YEAR.sub(" ", t)
    return [m.group(0) for m in _NUM.finditer(t)]


def tokens(text: str) -> set:
    """Числовые токены текста без знака (десятичные и целые от 100; годы, даты, номера — нет) — для сверки сопроводительного файла с отчётом."""
    return set(free_numbers(text))
