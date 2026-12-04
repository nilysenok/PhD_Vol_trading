"""ЕДИНАЯ команда отчёта круга и открытия full для любых ступеней (прежних и новых), четыре формы exp / T2a / T2b / T2p:

  python3 -m models_v2.gl3v.xgbtik.st3_otchet --suhoj --stupeni T4a_2          (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st3_otchet --check --krug N                  (пересборка без записи, сверка с файлами)
  python3 -m models_v2.gl3v.xgbtik.st3_otchet --otkryt --stupeni A,B --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

Регистрирует имена ступеней листов 2 и 3 и четвёртую форму в процессе и вызывает `otchet_run.main`. Пара (ступень, T2p) при первом
открытии — новая попытка в POPYTKI.csv; строки прежних форм кругов ≤ N не меняются (формы кругов берутся из POPYTKI.csv).
"""
from __future__ import annotations

import sys

from . import otchet_run, st3_forms, st3_stages


def main(argv=None) -> int:
    st3_stages.register()
    st3_forms.enable()
    return otchet_run.main(argv)


if __name__ == "__main__":
    sys.exit(main())
