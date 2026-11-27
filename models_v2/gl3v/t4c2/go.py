"""Запуск счёта цикла 2 гибрида h5 (вне `reg.CODE_FILES`: код счёта зарегистрирован, этот файл — только вход CLI).

  python3 -W ignore -m models_v2.gl3v.t4c2.go unit     единица dev: `run.run_unit` (ворота → лестница → F, контроли, абляции)
Запускать только через журнал: `python3 -W ignore -m models_v2.gl3v.common.zapusk start --task T4C2-h5-dev ... -- python3 -W ignore -m models_v2.gl3v.t4c2.go unit`.
"""
from __future__ import annotations

import sys

from models_v2.gl3v.t4c2 import run

if __name__ == "__main__":
    if sys.argv[1:] != ["unit"]:
        raise SystemExit(__doc__)
    u = run.run_unit()
    print("b0", u["b0"], "chain", u["chain"], "F m17", u["f_score"])
