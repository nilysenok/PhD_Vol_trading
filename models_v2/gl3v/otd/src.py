"""Чтение входов генератора OTD: каждый прочитанный файл запоминается с sha256 (для шапки таблицы)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P = "docs/otchety/gl3v/"
DASH = "—"


class OtdError(Exception):
    """Источник не найден или не проходит правила: сборка отказывает, ничего не пишет."""


def fmt(x, nd: int = 4) -> str:
    """Число с десятичной запятой; нет числа — тире."""
    if x is None or x == "" or x != x:
        return DASH
    return f"{float(x):.{nd}f}".replace(".", ",")


def fp(x) -> str:
    """p-значение: четыре знака, малые — в экспоненциальной записи."""
    v = num(x)
    if v is None:
        return DASH
    return fmt(v, 4) if v >= 1e-3 or v == 0 else f"{v:.1e}".replace(".", ",")


def num(s):
    """Строка источника -> float или None (пусто, тире, не число)."""
    try:
        return float(str(s).replace(",", ".").strip())
    except ValueError:
        return None


def cell(s) -> str:
    """Ячейка таблицы markdown: без переводов строки и вертикальных черт."""
    return str(s).replace("\n", " ").replace("|", "¦")


class Src:
    """Корень данных + журнал прочитанного. `scope()` собирает входы одной таблицы."""

    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self._scopes: list = []

    def text(self, rel: str) -> str:
        p = self.root / rel
        if not p.is_file():
            raise OtdError(f"нет файла {rel}")
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        for sc in self._scopes:
            sc[rel] = sha
        return data.decode("utf-8")

    def csv(self, rel: str) -> list:
        return list(csv.DictReader(io.StringIO(self.text(rel))))

    def csv_part(self, rel: str, pick, label: str) -> list:
        """Строки csv, выбранные `pick(строка)`; во входы идёт sha256 только выбранных строк: файл дописывают чужие листы (класс № 178 / 215)."""
        p = self.root / rel
        if not p.is_file():
            raise OtdError(f"нет файла {rel}")
        rows = [r for r in csv.DictReader(io.StringIO(p.read_text(encoding="utf-8"))) if pick(r)]
        sha = hashlib.sha256(repr([sorted((str(k), str(v)) for k, v in r.items()) for r in rows]).encode()).hexdigest()
        for sc in self._scopes:
            sc[f"{rel} [{label}]"] = sha
        return rows

    def json(self, rel: str):
        return json.loads(self.text(rel))

    def lines(self, rel: str) -> list:
        return self.text(rel).split("\n")

    def scope(self):
        src = self

        class _S:
            def __enter__(s):
                s.used = {}
                src._scopes.append(s.used)
                return s.used

            def __exit__(s, *a):
                src._scopes.remove(s.used)
        return _S()


def need(rows: list, what: str, **kw) -> dict:
    """Ровно одна строка списка dict с равенством по ключам kw; иначе отказ."""
    got = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in kw.items())]
    if len(got) != 1:
        raise OtdError(f"{what}: нужна одна строка {kw}, найдено {len(got)}")
    return got[0]


def md_row(text: str, first: str, start: int = 0) -> list | None:
    """Первая строка таблицы markdown после строки `start` с первой ячейкой == first -> список ячеек."""
    for ln in text.split("\n")[start:]:
        if ln.startswith("|"):
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            if c and c[0] == first:
                return c
    return None


def line_after(text: str, pattern: str) -> int:
    """Номер (с 0) первой строки, где есть регулярное выражение; нет — отказ."""
    for i, ln in enumerate(text.split("\n")):
        if re.search(pattern, ln):
            return i
    raise OtdError(f"нет строки по образцу {pattern!r}")
