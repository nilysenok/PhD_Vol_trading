"""T2S5: отчёты S5_DEV.md и S5_FULL.md (XGBoost h1, h5, h22) — генератор; числа только из рядов, мет, решений и реестра.

python3 -W ignore -m models_v2.gl3v.t2s5.report --write|--check dev|full    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
"""
from __future__ import annotations

import sys

from models_v2.gl3v.t2s5 import rep, spec as S

PATH = {"dev": S.DOC / "S5_DEV.md", "full": S.DOC / "S5_FULL.md"}
CASES = [S.CASES[h] for h in S.HS]
NOTE = ("XGBoost `n_jobs = 2`; вложение базы проверено побитно (`run control H`). "
        "↺ `lad.py`, `case.py`, `spec.py`, `rep.py` правились после регистрации лестниц (правило «S1 не нужна, если нет принятых ступеней» — повтор завершённой S1; "
        "сложность и выбор рекомендованной считаются против действующей рекомендованной по мета её рядов, а не против базы решений): у регистраций до правки `code_sha` прежний, "
        "ряды, ключи рядов и решения (42) не затронуты; все решения записаны по одному разу. Тесты листа — `tests/test_gl3v_t2s5_{chain,pit,reg,nest}.py` (проверки выбора, зёрен и калибровки внутри `chain`, `reg`).")


def build(scope: str) -> list:
    return rep.dev_text(CASES, "S5_DEV — XGBoost h1, h5, h22: дополнительное упрощение", S.CARD.name, NOTE) if scope == "dev" else rep.full_text(CASES, "S5_FULL — XGBoost h1, h5, h22: дополнительное упрощение", NOTE)


def main(a: list) -> int:
    return rep.main(a, PATH, build, "python3 -m models_v2.gl3v.t2s5.report --write|--check dev|full")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
