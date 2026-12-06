"""HARJ-ITOG2: командная строка. `--out` — сборка (таблицы, `ITOG.md`, `KONTROL.json`, ряды); `--check` — пересборка и сверка без записи (код возврата 1 при расхождении). Неизвестный флаг — отказ без записи.
`--versiya ID --ryady КАТАЛОГ --out КАТАЛОГ_ВЫХОДА` — те же таблицы двух периодов для другой версии по её рядам (`i2_versiya`); без параметров — базовая K14.W62 (`i2_b11`, решение владельца 06.12.2026, блок 11): готовые ряды `data/regen/gl3v/HARJ/CENTR/KANDIDAT`, пакет — `docs/plany/harj/ITOG2/`.
`--versiya ID --ryady КАТАЛОГ --check КАТАЛОГ_ВЫХОДА` — пересборка и побайтная сверка с выходом версии без записи (код 1 при расхождении).
Регистрация не нужна: клетка K14 посчитана и записана кругом 14 (`CENTR/REESTR.csv`), новых клеток сборка не считает. Потоки задаёт вызывающий (OMP_NUM_THREADS=2)."""
from __future__ import annotations

import sys
from pathlib import Path

USAGE = "usage: python3 -m models_v2.gl3v.harj_itog2.i2_komanda --out | --check | --versiya ID --ryady КАТАЛОГ --out КАТАЛОГ_ВЫХОДА | --versiya ID --ryady КАТАЛОГ --check КАТАЛОГ_ВЫХОДА"


def parse_versiya(argv: list):
    """(ID, каталог рядов, каталог выхода) из `--versiya ID --ryady DIR --out DIR` (порядок любой); иначе None."""
    if len(argv) != 6 or sorted(argv[0::2]) != ["--out", "--ryady", "--versiya"]:
        return None
    a = dict(zip(argv[0::2], argv[1::2]))
    return a["--versiya"], Path(a["--ryady"]), Path(a["--out"])


def parse_check(argv: list):
    """(ID, каталог рядов, каталог выхода) из `--versiya ID --ryady DIR --check DIR` (порядок любой); иначе None."""
    if len(argv) != 6 or sorted(argv[0::2]) != ["--check", "--ryady", "--versiya"]:
        return None
    a = dict(zip(argv[0::2], argv[1::2]))
    return a["--versiya"], Path(a["--ryady"]), Path(a["--check"])


def main(argv: list) -> int:
    v = parse_versiya(argv)
    if v is not None:
        from . import i2_versiya as VR  # noqa: PLC0415

        return VR.out(*v)
    v = parse_check(argv)
    if v is not None:
        from . import i2_versiya as VR  # noqa: PLC0415

        return VR.check(*v)
    if len(argv) != 1 or argv[0] not in ("--out", "--check"):
        print(USAGE, file=sys.stderr)
        return 2
    from . import i2_b11 as B  # noqa: PLC0415 — базовая с 06.12.2026: K14.W62 (прежняя базовая K11.Jl15 — `--versiya K11.Jl15 …`)

    return B.out() if argv[0] == "--out" else B.check()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
