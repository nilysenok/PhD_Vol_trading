"""HARJ-GLAVA3: команда. `python3 -m models_v2.gl3v.harj_gl3.g3_komanda --out` — пересборка и запись (`docs/plany/harj/GLAVA3/`, `data/regen/gl3v/HARJ/GLAVA3/`);
`--check` — пересборка и сверка с файлами БЕЗ записи, код 1 при расхождении. `--versiya ID --ryady КАТАЛОГ --out КАТАЛОГ_ВЫХОДА` — те же таблицы по рядам другой версии (`g3_versiya`); без параметров — базовая K14.W62 (`g3_baza`, решение владельца 06.12.2026, блок 11): готовые ряды `data/regen/gl3v/HARJ/CENTR/KANDIDAT`, пакет — `docs/plany/harj/GLAVA3/`.
Любой другой аргумент — отказ без записи."""
from __future__ import annotations

import sys
from pathlib import Path

from . import g3_vyhod as V

USAGE = "использование: python3 -m models_v2.gl3v.harj_gl3.g3_komanda --out | --check | --versiya ID --ryady КАТАЛОГ --out КАТАЛОГ_ВЫХОДА | --versiya ID --ryady КАТАЛОГ --check КАТАЛОГ_ВЫХОДА"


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
        from . import g3_versiya as VR  # noqa: PLC0415

        return VR.out(*v)
    v = parse_check(argv)
    if v is not None:
        from . import g3_versiya as VR  # noqa: PLC0415

        return VR.check(*v)
    if argv in (["--out"], ["--check"]):
        from . import g3_baza as BZ  # noqa: PLC0415 — базовая с 06.12.2026: K14.W62

        return BZ.out() if argv == ["--out"] else BZ.check()
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
