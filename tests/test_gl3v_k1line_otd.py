"""Л1 (Ж-332), отчёт R13: подраздел «механический компонент цели» — вторая линия сигнала (`r13k1`), проверка текста (`r11chk.check_line`).
Мутанты на реальном тексте: гибрид с сигналом в таблице целей «Итог»; цель 0,300 засчитана; одна версия плацебо. Чтение источников — своё, без модулей `otd.r13k1`."""
import csv
import re
from pathlib import Path

import pytest

from models_v2.gl3v.otd import itog, otchet, r11chk
from models_v2.gl3v.otd.src import P, Src

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / P


@pytest.fixture(scope="module")
def report() -> str:
    if itog.release(Src(ROOT)) < 13 or not (G / "T4/K1/K1S_UST.md").is_file():
        pytest.skip("выпуск R13 ещё не заморожен")
    return otchet.text(Src(ROOT), "нет git")


def section(t: str, start: str) -> list:
    lines = t.split("\n")
    i = next(k for k, ln in enumerate(lines) if ln.startswith("## " + start))
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
    return lines[i:j]


def rows_of(sec: list) -> list:
    return [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in sec if ln.startswith("| ") and not ln.startswith("|---")][1:]


def test_honest_report_has_no_line_two_remarks(report):
    assert itog.check_text(report) == []
    assert r11chk.check_line(r11chk.sections(report)) == []


def test_main_table_four_models_numbers_from_files_and_hybrid_not_in_goals(report):
    rows = rows_of(section(report, "(и1в) "))
    assert [r[0] for r in rows] == ["Гибрид h1 + K1s", "HAR-J h1 + K1s", "XGBoost h1 + K1s", "LightGBM h1 + K1s"]
    full = list(csv.DictReader((G / "T4/K1/K1S_FULL.csv").open(encoding="utf-8")))
    a = next(r for r in full if r["family"] == "A" and r["window"] == "full")
    assert rows[0][5] == f"{float(a['m17_new']):.4f}".replace(".", ",")                      # 0,3091 — из файла, не из генератора
    b = next(r for r in full if r["family"] == "B" and r["window"] == "full")
    assert rows[3][5] == f"{float(b['m17_base']):.4f}".replace(".", ",")
    assert all(r[8].startswith("нет") for r in rows)
    assert "не достигнута" in rows[0][9] and "достигнута" not in rows[1][9]
    goals = section(report, "Итог")
    hy = next(r for r in rows_of(goals) if r[0] == "Гибрид" and r[1] == "1")
    assert hy[3] != rows[0][5] and "K1s" not in "\n".join(goals)                                  # в таблице целей — без сигнала


def test_h5_reference_and_threshold_not_reached(report):
    rows = rows_of(section(report, "(и1в2) "))
    assert len(rows) == 5 and all(int(r[4]) < int(r[5]) and "не исполняется" in r[6] for r in rows)


def test_placebo_both_versions_every_window(report):
    rows = rows_of(section(report, "(и1в3) "))
    got = {}
    for r in rows:
        got.setdefault((r[0], r[2]), set()).add(r[4])
    assert set(got) == {("1", "dev"), ("1", "full"), ("5", "dev"), ("5", "full")}
    assert all(v == {"200", "10000"} for v in got.values())


def test_mutation_hybrid_with_signal_in_goal_table_is_caught(report):
    sig = rows_of(section(report, "(и1в) "))[0][5]
    lines = report.split("\n")
    k = next(n for n, ln in enumerate(lines) if ln.startswith("| Гибрид | 1 |"))
    cells = lines[k].split("|")
    cells[4] = f" {sig} "                                                                          # текущая М17 гибрида = число с сигналом; сама таблица итога согласована («нет»: выше цели)
    lines[k] = "|".join(cells)
    mutant = "\n".join(lines)
    assert mutant != report and itog.check_text(mutant)
    assert any("гибрида с сигналом" in b for b in itog.check_text(mutant))
    lines2 = report.split("\n")
    lines2[k] = lines2[k].replace("T4C12H1.F", "T4C12H1.F + K1s", 1)
    assert any("Итог" in b for b in itog.check_text("\n".join(lines2)))


def test_mutation_goal_counted_for_hybrid_with_signal_is_caught(report):
    lines = report.split("\n")
    k = next(n for n, ln in enumerate(lines) if ln.startswith("| Гибрид h1 + K1s |"))
    m = list(lines)
    m[k] = lines[k].replace("— не достигнута", "достигнута", 1)
    assert any("цель засчитана" in b for b in itog.check_text("\n".join(m)))
    m[k] = lines[k].replace("| нет — с сигналом, в основной выпуск не включён |", "| да |", 1)
    assert any("«Итог»" in b for b in itog.check_text("\n".join(m)))


def test_mutation_single_placebo_version_is_caught(report):
    for drop in ("10000", "200"):
        kept = [ln for ln in report.split("\n") if not (re.match(r"^\| \d+ \| (основной|справочно) \| (dev|full) \|", ln) and f"| {drop} |" in ln)]
        assert len(kept) < len(report.split("\n"))
        bad = itog.check_text("\n".join(kept))
        assert any("версии плацебо" in b for b in bad), drop


def test_generator_mutants_all_caught_and_no_typed_numbers(report):
    muts = r11chk.mutants_line(report)
    assert len(muts) == 4
    for what, mut in muts:
        assert mut != report and itog.check_text(mut), what
    src = (Path(otchet.__file__).parent / "r13k1.py").read_text(encoding="utf-8")
    assert not re.findall(r"(?<![\w.`/-])0,\d{3,}(?![\w])", src)


def test_closed_reports_r11_r12_have_no_line_two():
    for n in (11, 12):
        p = G / f"OTCHET_R{n}.md"
        if p.is_file():
            assert "(и1в" not in p.read_text(encoding="utf-8")
