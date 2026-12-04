"""ЕДИНАЯ команда отчёта круга и открытия full для ВСЕХ ступеней (st2–st8 и круга 3 — Т15, Т12_15), восемь форм:

  python3 -m models_v2.gl3v.xgbtik.st10_otchet --suhoj --stupeni T12_15                 (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st10_otchet --check --krug N
  python3 -m models_v2.gl3v.xgbtik.st10_otchet --peresobrat --krug N
  python3 -m models_v2.gl3v.xgbtik.st10_otchet --svodka [--check]
  python3 -m models_v2.gl3v.xgbtik.st10_otchet --otkryt --stupeni A,B [--formy …] --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

Регистрирует имена ступеней круга 3 (число входов 25 в таблице выбора) и вызывает `st9_otchet.main` (он регистрирует st8 и включает восемь форм последним).
Справочные ступени T15_0 и T15j_0 (опора без деревьев) — в `otchet_odnost.SPRAVKA`: в полных таблицах есть, в выбор картин А и Б не входят.
"""
from __future__ import annotations

import sys

from . import st9_otchet, st10_stages


def main(argv=None) -> int:
    st10_stages.register()
    return st9_otchet.main(argv)


if __name__ == "__main__":
    sys.exit(main())
