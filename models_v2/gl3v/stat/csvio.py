"""Общий вывод генераторов листа Р4-STAT: CSV с фиксированным числом знаков, `--write` и `--check` (пересчёт и сверка, ничего не пишет), отказ на неизвестном аргументе."""
from __future__ import annotations

import csv
import io
import json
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


def snap_path(name: str) -> Path:
    from . import series as S  # noqa: PLC0415

    return S.STAT / "INPUTS" / f"{name}_FIX.json"


def run(argv: list, out: Path, build: Callable[[], str], name: str, snap: bool = False) -> int:
    """`--write` пишет файл, `--check` сверяет пересчёт с файлом (rc 1 при расхождении, ничего не пишет); иное — rc 2 до любой записи или расчёта.

    `snap=True` (класс № 178): `--write` снимает входы FIX (sha манифестов, поля версий) в `STAT/INPUTS/<name>_FIX.json` и считает по снимку;
    `--check` читает снимок и считает по нему, живой манифест не нужен; нет снимка — отказ."""
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print(f"usage: {name} --write | --check", file=sys.stderr)
        return 2
    if not snap:
        return _finish(argv[0], out, build())
    from . import series as S  # noqa: PLC0415

    sp = snap_path(name)
    if argv[0] == "--check" and not sp.exists():
        print(f"ОТКАЗ: нет снимка входов {sp.name}: нужен `--write`")
        return 1
    shot = S.take_snapshot() if argv[0] == "--write" else json.loads(sp.read_text(encoding="utf-8"))
    with S.use_snapshot(shot):
        text = build()
    if argv[0] == "--write":
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(shot, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return _finish(argv[0], out, text)


def _finish(mode: str, out: Path, text: str) -> int:
    if mode == "--write":
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"записано {out}")
        return 0
    same = out.exists() and out.read_text(encoding="utf-8") == text
    print(f"OK: {out.name} совпадает с пересчётом" if same else f"ОТКАЗ: {out.name} расходится с пересчётом или файла нет")
    return 0 if same else 1
