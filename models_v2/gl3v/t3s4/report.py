"""T3S4: отчёты S4_DEV.md и S4_FULL.md (LightGBM h5) — генератор; числа только из рядов, мет, решений и реестра.

python3 -W ignore -m models_v2.gl3v.t3s4.report --write|--check dev|full    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
"""
from __future__ import annotations

import sys

from models_v2.gl3v.t2s5 import rep
from models_v2.gl3v.t3s4 import spec as S

PATH = {"dev": S.DOC / "S4_DEV.md", "full": S.DOC / "S4_FULL.md"}
NOTE = ("LightGBM `n_jobs = 2`; вложение базы и ряда ABL проверено побитно (`run control`). GF250 решена по готовому ряду ABL (вход, не расчёт). "
        "↺ общий код `t2s5/{lad,case,rep}.py` и `t3s4/spec.py` правились после регистрации части ступеней (см. `S5_DEV.md`): у ранних регистраций `code_sha` прежний, ряды, ключи рядов и решения (42) не затронуты. "
        "Тесты листа — `tests/test_gl3v_t3s4_{chain,pit,reg,nest}.py`.")


def build(scope: str) -> list:
    return rep.dev_text([S.C], "S4_DEV — LightGBM h5: дополнительное упрощение", S.CARD.name, NOTE) if scope == "dev" else rep.full_text([S.C], "S4_FULL — LightGBM h5: дополнительное упрощение", NOTE)


def main(a: list) -> int:
    return rep.main(a, PATH, build, "python3 -m models_v2.gl3v.t3s4.report --write|--check dev|full")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
