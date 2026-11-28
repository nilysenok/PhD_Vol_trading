"""Общий вывод генераторов листа Р4-STAT: CSV с фиксированным числом знаков, `--write` и `--check` (пересчёт и сверка, ничего не пишет), отказ на неизвестном аргументе."""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path
from typing import Callable


def cell(x) -> str:
    if isinstance(x, bool):
        return "да" if x else "нет"
    if isinstance(x, float):
        return "" if x != x else format(x, ".10g")
    return "" if x is None else str(x)


def to_text(rows: list, cols: list) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow([cell(r.get(c)) for c in cols])
    return buf.getvalue()


def run(argv: list, out: Path, build: Callable[[], str], name: str) -> int:
    """`--write` пишет файл, `--check` сверяет пересчёт с файлом (rc 1 при расхождении, ничего не пишет); иное — rc 2 до любой записи или расчёта."""
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print(f"usage: {name} --write | --check", file=sys.stderr)
        return 2
    text = build()
    if argv[0] == "--write":
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"записано {out}")
        return 0
    same = out.exists() and out.read_text(encoding="utf-8") == text
    print(f"OK: {out.name} совпадает с пересчётом" if same else f"ОТКАЗ: {out.name} расходится с пересчётом или файла нет")
    return 0 if same else 1
