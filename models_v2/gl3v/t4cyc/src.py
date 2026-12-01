"""Р11-CYC: чтение входов (только отчёты и таблицы), форматы чисел, ошибка листа.

Источник — каталог `docs/otchety/gl3v/` рабочей копии. `Src(overlay=...)` подменяет текст файла в памяти: так тесты подкладывают ошибки, не трогая диск.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P = "docs/otchety/gl3v/"
T4 = P + "T4/"
DASH = "—"
SC = {"O": "О", "C": "С"}  # латиница из CSV → кириллица отчёта


FIX_ARCH_COMMIT = "ac7437be"  # коммит выпуска FIX R12: манифесты читаются из `FIX/arhiv/FIX_h<h>_<commit>.json`, не из живых (класс № 178)


def fix_closed(rel: str) -> str:
    """Путь, из которого читается манифест FIX: для `FIX/FIX_h<h>.json` — архивная копия выпуска R12; прочие пути без изменений."""
    m = re.fullmatch(re.escape(P) + r"FIX/FIX_h(\d+)\.json", rel)
    return f"{P}FIX/arhiv/FIX_h{m.group(1)}_{FIX_ARCH_COMMIT}.json" if m else rel


class CycError(Exception):
    pass


def fmt(x, d: int = 4) -> str:
    """Число с десятичной запятой; None, пусто, NaN — тире."""
    if x is None or x == "" or x == DASH:
        return DASH
    v = float(x)
    return DASH if v != v else f"{v:.{d}f}".replace(".", ",")


def num(s):
    try:
        v = float(str(s).replace(",", "."))
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def flag(s) -> bool:
    return str(s).strip().lower() in ("true", "1", "да")


class Src:
    def __init__(self, root: Path = ROOT, overlay: dict | None = None):
        self.root, self.overlay = Path(root), dict(overlay or {})
        self.reads: set = set()

    def _raw(self, rel: str) -> bytes:
        self.reads.add(rel)
        if rel in self.overlay:
            v = self.overlay[rel]
            return v if isinstance(v, bytes) else v.encode("utf-8")
        p = self.root / rel
        if not p.is_file():
            raise CycError(f"нет файла: {rel}")
        return p.read_bytes()

    def exists(self, rel: str) -> bool:
        return rel in self.overlay or (self.root / rel).is_file()

    def text(self, rel: str) -> str:
        return self._raw(rel).decode("utf-8")

    def lines(self, rel: str) -> list:
        return self.text(rel).split("\n")

    def csv(self, rel: str) -> list:
        return list(csv.DictReader(io.StringIO(self.text(rel))))

    def json(self, rel: str):
        return json.loads(self.text(rel))

    def sha16(self, rel: str) -> str:
        return hashlib.sha256(self._raw(rel)).hexdigest()[:16]


    def prefix_sha16(self, rel: str, n: int):
        """sha256[:16] первых `n` строк файла (с их переводами строки); None, если в файле меньше `n` строк."""
        parts = self._raw(rel).split(b"\n")
        if len(parts) - 1 < n:
            return None
        return hashlib.sha256(b"\n".join(parts[:n]) + b"\n").hexdigest()[:16]


def md_rows(text: str, header_start: str) -> list:
    """Строки markdown-таблицы под заголовком раздела `header_start` (до следующего «##»): список ячеек без пустых краёв."""
    out, on = [], False
    for ln in text.split("\n"):
        if ln.startswith("## "):
            if on:
                break
            on = ln.startswith(header_start)
            continue
        if on and ln.startswith("|") and not re.match(r"^\|[-: |]+\|?$", ln):
            out.append([c.strip() for c in ln.strip().strip("|").split("|")])
    return out[1:] if out else []  # без шапки


def first_line_with(lines: list, prefix: str, start: int = 0):
    for k in range(start, len(lines)):
        if lines[k].startswith(prefix):
            return k
    return None
