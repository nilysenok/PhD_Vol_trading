"""HARJ-OKNO2: `python3 -m models_v2.gl3v.harj_okno2 --all` — счёт семи окон новой базовой и запись выходов (отказ, если `OKNO2/KARTOCHKA.md` не закоммичена в HEAD); `--check` — пересчёт и сверка с файлами БЕЗ записи (код 1 при расхождении).
Другой аргумент — отказ без записи. Потоки задаёт вызывающий (OMP_NUM_THREADS=2)."""
from __future__ import annotations

import sys


def main(argv: list) -> int:
    if argv not in (["--all"], ["--check"]):
        print("использование: python3 -m models_v2.gl3v.harj_okno2 --all | --check", file=sys.stderr)
        return 2
    from . import o2_vyhody as V  # noqa: PLC0415

    return V.out() if argv == ["--all"] else V.check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
