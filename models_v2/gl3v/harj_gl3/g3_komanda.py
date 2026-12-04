"""HARJ-GLAVA3: команда. `python3 -m models_v2.gl3v.harj_gl3.g3_komanda --out` — пересборка и запись (`docs/plany/harj/GLAVA3/`, `data/regen/gl3v/HARJ/GLAVA3/`);
`--check` — пересборка и сверка с файлами БЕЗ записи, код 1 при расхождении. Любой другой аргумент — отказ без записи."""
from __future__ import annotations

import sys

from . import g3_vyhod as V


def main(argv: list) -> int:
    if argv == ["--out"]:
        return V.out()
    if argv == ["--check"]:
        return V.check()
    print("использование: python3 -m models_v2.gl3v.harj_gl3.g3_komanda --out | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
