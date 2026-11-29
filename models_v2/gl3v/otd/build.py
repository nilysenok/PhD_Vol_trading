"""CLI: `python3 -W ignore -m models_v2.gl3v.otd.build --write | --check | --check-known`."""

from __future__ import annotations

import sys
from pathlib import Path

from . import harj, hyb, render, t1
from .src import ROOT, OtdError, Src

OUT_REL = "docs/otchety/gl3v/OTD"


def outputs(root: Path = ROOT) -> dict:
    """Имя файла -> текст; ничего не пишет. Отказ источника — OtdError."""
    src = Src(root)
    head = render.head_sha(Path(root))
    res = {}
    for mod in (t1, harj, hyb):
        doc = mod.build(src)
        res[doc.name + ".csv"] = render.csv_text(doc)
        res[doc.name + ".md"] = render.md_text(doc, head)
    return res


def cmd_write(root: Path = ROOT) -> int:
    try:
        res = outputs(root)
    except OtdError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    out = Path(root) / OUT_REL
    out.mkdir(parents=True, exist_ok=True)
    for name, text in res.items():
        (out / name).write_text(text, encoding="utf-8")
    print("записаны: " + ", ".join(res))
    return 0


def cmd_check(root: Path = ROOT) -> int:
    """Только чтение: файлы против пересборки; расхождение — rc 1."""
    try:
        res = outputs(root)
    except OtdError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    bad = []
    for name, text in res.items():
        p = Path(root) / OUT_REL / name
        if not p.is_file():
            bad.append(f"нет файла {name}")
        elif render.norm(p.read_text(encoding="utf-8")) != render.norm(text):
            bad.append(f"{name} расходится с пересборкой из источников")
    if bad:
        print("ОТКАЗ: " + "; ".join(bad) + " (нужен --write)")
        return 1
    print("сверка ок")
    return 0


def cmd_known() -> int:
    from .known import run
    return run()


def main(argv: list) -> int:
    cmds = {"--write": cmd_write, "--check": cmd_check, "--check-known": cmd_known}
    if len(argv) != 1 or argv[0] not in cmds:
        print(f"использование: python3 -W ignore -m models_v2.gl3v.otd.build {' | '.join(cmds)} (неизвестный аргумент: {argv})", file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
