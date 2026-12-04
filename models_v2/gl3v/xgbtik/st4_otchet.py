"""ЕДИНАЯ команда отчёта круга и открытия full (в том числе ступеней Т9), четыре формы:

  python3 -m models_v2.gl3v.xgbtik.st4_otchet --suhoj --stupeni T9n_a                  (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st4_otchet --otkryt --stupeni A,B --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

Регистрирует имена ступеней листов 2–4 и вызывает `st3_otchet.main`.
"""
from __future__ import annotations

import sys

from . import st3_otchet, st4_stages


def main(argv=None) -> int:
    st4_stages.register()
    return st3_otchet.main(argv)


if __name__ == "__main__":
    sys.exit(main())
