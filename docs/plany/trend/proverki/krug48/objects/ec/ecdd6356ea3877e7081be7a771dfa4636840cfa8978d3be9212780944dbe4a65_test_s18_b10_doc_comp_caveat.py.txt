"""S-B10-FIX (тестировщик, Ж-260/261; проверка S_B10_VERIFY.md, дефект 3): формулировка COMP «π и C обучаются, изменение F устойчиво» без оговорки читается как «параметры восстановлены».
В `S_B10_REPORT.md` в разделе 3 (ответ A-B10) и разделе 4 (B10-DEC) и в тексте строки B10-DEC файла `S_B10_DEC.csv` рядом с вердиктом COMP должна стоять оговорка: вердикт COMP — о прогнозе F;
M.G4 красный, идентифицируемость π и C не подтверждена; доля месяцев b ≠ 0 в нулевой синтетике (число). Готовые файлы только читаются. На текущем коде оговорки нет — xfail(strict) до правки автора;
контрольные тесты (вердикт COMP на месте; детектор оговорки ловит текст без неё и принимает текст с ней) проходят."""
import re

import pandas as pd
import pytest

from models_v2.s18 import b10_eval as E

REPORT = E.REP / "S_B10_REPORT.md"
VERDICT = "π и C обучаются, изменение F устойчиво"
SHARE = re.compile(r"b\s*≠\s*0[^.\n]{0,160}?\d[.,]\d+|\d[.,]\d+[^.\n]{0,160}?b\s*≠\s*0")     # число рядом с «b ≠ 0» (доля месяцев в нуле)


def caveat_missing(text: str) -> list:
    """Что отсутствует в тексте рядом с вердиктом COMP (пусто — оговорка есть)."""
    low = text.lower()
    need = (("M.G4" in text, "M.G4"), ("красн" in low, "«красный»"), ("идентифицируемост" in low and ("не подтвержд" in low), "«идентифицируемость … не подтверждена»"),
            (bool(re.search(r"о прогноз\w* F|прогноз\w* F\b", text)), "«о прогнозе F»"), (bool(SHARE.search(text)), "доля месяцев b ≠ 0 в нулевой синтетике (число)"))
    return [name for ok, name in need if not ok]


def section(n: int) -> str:
    parts = re.split(r"(?m)^## ", REPORT.read_text(encoding="utf-8"))
    return next(p for p in parts if p.startswith("%d. " % n))


def dec_text() -> str:
    d = pd.read_csv(E.REP / "S_B10_DEC.csv", comment="#").set_index("id")
    return str(d.loc["B10-DEC", "text"])


def test_control_verdict_comp_is_present_in_all_three_places():
    assert VERDICT in section(3) and VERDICT in section(4) and VERDICT in dec_text()


def test_control_detector_catches_text_without_caveat_and_accepts_text_with_it():
    assert caveat_missing("COMP: " + VERDICT + ".") != []
    ok = ("COMP: " + VERDICT + " (вердикт COMP — о прогнозе F; M.G4 красный: идентифицируемость π и C не подтверждена; в нулевой синтетике b ≠ 0 в 0.72 месяцев, в данных 0.80).")
    assert caveat_missing(ok) == []


def test_report_section_3_has_caveat_next_to_comp():
    assert caveat_missing(section(3)) == []


def test_report_section_4_has_caveat_next_to_comp():
    assert caveat_missing(section(4)) == []


def test_dec_csv_b10_dec_text_has_caveat_next_to_comp():
    assert caveat_missing(dec_text()) == []
