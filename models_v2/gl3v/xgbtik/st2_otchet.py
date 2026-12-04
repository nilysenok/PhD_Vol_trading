"""`otchet_run` с именами новых ступеней: `python3 -m models_v2.gl3v.xgbtik.st2_otchet --suhoj --stupeni T7` (открытие — те же ключи).

Регистрирует T5a, T6a, T6b, T6v, T7, T7_6, T6_5a в процессе и вызывает `otchet_run.main`; сама ничего не открывает.
"""
from __future__ import annotations

import sys

from . import otchet_run, st2_stages


def main(argv=None) -> int:
    st2_stages.register()
    return otchet_run.main(argv)


if __name__ == "__main__":
    sys.exit(main())
