"""ЕДИНАЯ команда отчёта круга и открытия full для ВСЕХ ступеней (прежних и листов 2–5), четыре формы:

  python3 -m models_v2.gl3v.xgbtik.st5_otchet --suhoj --stupeni T10_a                  (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st5_otchet --otkryt --stupeni A,B --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

Регистрирует имена ступеней листов 2–5 и вызывает `st3_otchet.main`.
"""
from __future__ import annotations

import sys

from . import st3_otchet, st5_stages


def main(argv=None) -> int:
    st5_stages.register()
    return st3_otchet.main(argv)


if __name__ == "__main__":
    sys.exit(main())
