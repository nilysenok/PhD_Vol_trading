"""Р8-K1: отчёты ступени S-K1. `python3 -W ignore -m models_v2.gl3v.t4k1.rep --write` пишет K1_DEV.md, K1_R1.csv, K1_YEARS.csv, K1_TICK.csv (и K1_FULL.md, K1_FULL.csv, если full посчитан);
`--check` пересобирает всё из рядов и сверяет с файлами, ничего не пишет (код возврата 1 при расхождении). Файл с иным содержимым не перезаписывается. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import sys

from models_v2.gl3v.t4k1 import iofull, ladder as LD, repdev, repfull, reg as RG, run as RUN

FLAGS = {"--write", "--check"}


def targets() -> dict:
    out = repdev.build()
    if repfull.available():
        out |= repfull.build()
    return out


def check() -> list:
    bad = []
    for name, text in targets().items():
        p = RG.DOC / name
        if not p.exists():
            bad.append(f"{name}: файла нет")
        elif p.read_text(encoding="utf-8") != text:
            bad.append(f"{name}: не совпал с пересборкой из рядов")
    return bad


def write() -> list:
    t = targets()
    for name, text in t.items():
        p = RG.DOC / name
        if p.exists() and p.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{name}: уже есть с иным содержимым, перезапись отказана")
    for name, text in t.items():
        p = RG.DOC / name
        if not p.exists():
            p.write_text(text, encoding="utf-8")
    return list(t)


def main(a: list) -> int:
    if len(a) != 1 or a[0] not in FLAGS:
        raise SystemExit(f"нужен ровно один из {sorted(FLAGS)}: отказ без записи")
    if a[0] == "--check":
        bad = check()
        print("\n".join(bad) if bad else "K1: отчёты совпадают с пересборкой")
        return 1 if bad else 0
    print("записано:", write())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
