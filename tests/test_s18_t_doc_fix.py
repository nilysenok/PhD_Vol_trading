"""S-T-FIX (Ж-262/Ж-263), тестировщик: отчёт `S_TL_REPORT.md` (генератор `t_doc.current` на tmp-копии) — раздел 0 называет ОБЕ причины красного W.G6 (б):
калибровку уровня m процедуры R и сжатие сеткой λ (λ ≥ 10⁻³); вывод содержит «компонент практически не сдвигает прогноз» с числом max |ln(C_T/C_R)| из `S_TL_DEC.csv`
(строка ln(C_T/C_R): квантили q01 / q50 / q99); знак Δ не подан как содержательное улучшение. Настоящие файлы только читаются; `data/`, `docs/` не пишутся."""
import re
import shutil

import pytest

from models_v2.s18 import t_doc as D
from models_v2.s18 import t_eval as E

REP, CKPT = E.REP, E.CKPT
PHRASE = "компонент практически не сдвигает прогноз"


@pytest.fixture(scope="module")
def text(tmp_path_factory):
    r = tmp_path_factory.mktemp("rep")
    for pat in ("S_TL_*.csv", "S_T_C0.csv", "S_T_DATA.md", "GATES_T_*.md"):
        for p in REP.glob(pat):
            shutil.copyfile(p, r / p.name)
    return D.current(r, CKPT)


def section0(t: str) -> str:
    i, j = t.find("## 0."), t.find("## 1.")
    assert 0 <= i < j
    return t[i:j]


def max_abs_ln() -> float:
    row = next(l for l in (REP / "S_TL_DEC.csv").read_text(encoding="utf-8").splitlines() if l.startswith("ln(C_T/C_R)"))
    q = {k: float(v) for k, v in re.findall(r"q(01|50|99) (-?[0-9.]+(?:e-?\d+)?)", row)}
    return max(abs(q["01"]), abs(q["99"]))


def numbers(s: str) -> list:
    """числа в тексте: 0,000241 / 2.41e-4 / 2,41e-04 / 2,41·10⁻⁴"""
    out = []
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*(?:[eе]\s*(-?\d+)|[·×x]\s*10\s*([⁻-]?)([⁰¹²³⁴⁵⁶⁷⁸⁹\d]+))?", s):
        v = float(m.group(1).replace(",", "."))
        if m.group(2):
            v *= 10.0 ** int(m.group(2))
        elif m.group(4):
            e = int(m.group(4).translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")))
            v *= 10.0 ** (-e if m.group(3) else e)
        out.append(v)
    return out


def test_helpers_known_answer():
    for s in ("0,000241", "2.41e-4", "2,41·10⁻⁴"):
        assert numbers(s) == [pytest.approx(2.41e-4)], s
    assert max_abs_ln() == pytest.approx(0.00024074, rel=1e-6)


def test_section0_names_both_causes_of_wg6_b(text):
    s = section0(text)
    assert "W.G6 (б)" in s and re.search(r"калибровк\w* (?:уровня )?m", s)
    assert re.search(r"сжат\w*[^.]{0,80}сетк\w*[^.]{0,80}λ|сетк\w*[^.]{0,80}λ[^.]{0,80}сжат\w*", s) and re.search(r"10⁻³|0[.,]001|1e-3", s)


def test_conclusion_says_component_barely_moves_forecast_with_number(text):
    assert PHRASE in text
    sent = next(s for s in re.split(r"(?<=[.!?])\s+|\n", text) if PHRASE in s)
    want = max_abs_ln()
    assert any(abs(v - want) <= 0.02 * want for v in numbers(sent)), sent


def test_sign_of_delta_not_presented_as_substantive_improvement(text):
    assert re.search(r"не\s+(?:является\s+|означает\s+)?содержательн\w+\s+улучшени\w*", text)
    for m in re.finditer(r"знак минус — улучшение", text):
        assert re.search(r"не\s+(?:является\s+|означает\s+)?содержательн", text[m.start(): m.start() + 400])


def test_honest_side_report_rebuilds_and_has_wg6_disclosure(text):
    assert text.startswith("# " + D.FIRST) and "W.G6 (б) красный" in section0(text)
