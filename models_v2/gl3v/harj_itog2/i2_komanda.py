"""HARJ-ITOG2: командная строка. `--out` — сборка (таблицы, `ITOG.md`, `KONTROL.json`, ряды); `--check` — пересборка и сверка без записи (код возврата 1 при расхождении). Неизвестный флаг — отказ без записи.
Регистрация не нужна: пары K11.Jl15 и K11.Jl15.T2019 зарегистрированы кругом 11. Потоки задаёт вызывающий (OMP_NUM_THREADS=2)."""
from __future__ import annotations

import sys


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--out", "--check"):
        print("usage: python3 -m models_v2.gl3v.harj_itog2.i2_komanda --out | --check", file=sys.stderr)
        return 2
    from . import i2_vyhody as V  # noqa: PLC0415

    return V.out() if argv[0] == "--out" else V.check()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
