"""Итоговый отчёт XGBoost, подложенные ошибки (№ 125): перевёрнутые «лучше / хуже» и знак, «достигнута» при факте выше цели, подменённое число в md,
pending засчитан закрытым, число вписано в генератор. Мутант — копия модулей во временном каталоге; нет фрагмента мутации — тест падает."""
from __future__ import annotations

import hashlib
import importlib
import itertools
import re
import shutil
import sys
from pathlib import Path

import pytest

from models_v2.gl3v.xgbfix import itog_base as B, itog_build, itog_cmds, itog_gates as G, itog_run, itog_scan, itog_text as T

SRC = Path(itog_base_file := B.__file__).resolve().parent
COUNTER = itertools.count()
ROOT = B.ROOT


def make_mutant(tmp: Path, edits: list[tuple[str, str, str]]):
    """Копия itog_*.py с правками (файл, фрагмент, замена); фрагмента нет — AssertionError."""
    name = f"itogmut{next(COUNTER)}"
    d = tmp / name
    d.mkdir()
    for p in SRC.glob("itog_*.py"):
        shutil.copy(p, d / p.name)
    (d / "__init__.py").write_text("", encoding="utf-8")
    for fn, old, new in edits:
        text = (d / fn).read_text(encoding="utf-8")
        assert old in text, f"фрагмент мутации не найден в {fn}: {old!r}"
        (d / fn).write_text(text.replace(old, new), encoding="utf-8")
    sys.path.insert(0, str(tmp))
    importlib.invalidate_caches()
    try:
        return {m: importlib.import_module(f"{name}.{m}") for m in ("itog_base", "itog_build", "itog_text", "itog_gates", "itog_scan")}, d
    finally:
        sys.path.remove(str(tmp))


@pytest.fixture(autouse=True)
def clean_modules():
    before = set(sys.modules)
    yield
    for m in set(sys.modules) - before:
        if m.startswith("itogmut"):
            del sys.modules[m]


def honest_text() -> str:
    return itog_build.build(B.Data(ROOT))


def build_mutant(mods) -> str:
    return mods["itog_build"].build(mods["itog_base"].Data(ROOT))


def detected(tmp: Path, text: str) -> list[str]:
    """Честный `--check` видит расхождение подложенного текста с пересборкой."""
    p = tmp / "OTCHET_XGB.md"
    p.write_text(text, encoding="utf-8")
    return [x for x in itog_run.check({p: honest_text()}) if "расходится" in x]


def text_known(Tm) -> None:
    assert Tm.reach(1.0, 1.1) == "достигнута" and Tm.reach(1.2, 1.1) == "не достигнута"
    assert Tm.vs_word(-0.1) == "лучше" and Tm.vs_word(0.1) == "хуже"
    assert abs(Tm.dev_pct(0.45, 0.5) + 10.0) < 1e-12 and Tm.flag_word(True) == "выполнено"
    # D1 выше цели → «по годам не достигнута» при достигнутой цели по бумагам; D1 ниже цели → «достигнута»
    assert Tm.reach_both(0.4, 0.6, 0.5).endswith("по годам (D1) не достигнута") and Tm.reach_both(0.6, 0.4, 0.5).endswith("по годам (D1) достигнута")
    # «различие не подтверждено» при p ≥ 0,05 (граница включена), «подтверждено» при p < 0,05
    assert Tm.diff_word(0.05) == "не подтверждено" and Tm.diff_word(0.0950) == "не подтверждено" and Tm.diff_word(0.049) == "подтверждено"
    # знак и доля «остаётся X % разницы»
    assert Tm.remain_phrase(-10.0, -20.0) == "остаётся 50,0 % разницы без калибровки" and Tm.remain_phrase(2.0, -5.0) == "знак разницы меняется"


def gates_known(Gm) -> None:
    g = Gm.parse_gates("## G1 x\nEVIDENCE: pending\n## G2 y\nEVIDENCE: вывод\n")
    assert [x.closed for x in g] == [False, True]
    assert Gm.summarize(g)["closed"] == 1


def test_known_answers_pass_on_honest_modules():
    text_known(T)
    gates_known(G)


TEXT_MUTANTS = [
    ("reach_ge", "itog_text.py", "fact <= goal", "fact >= goal"),
    ("vs_word_flipped", "itog_text.py", "if delta_pct < 0:", "if delta_pct > 0:"),
    ("dev_pct_base_flipped", "itog_text.py", "fact / goal - 1.0", "goal / fact - 1.0"),
    ("flag_word_flipped", "itog_text.py", 'return "выполнено" if ok else "не выполнено"', 'return "не выполнено" if ok else "выполнено"'),
    ("d1_reached_by_tickers", "itog_text.py", "по годам (D1) {reach(by_years, goal)}", "по годам (D1) {reach(by_tickers, goal)}"),
    ("diff_confirmed_up_to_half", "itog_text.py", 'if p < ALPHA else "не подтверждено"', 'if p < 0.5 else "не подтверждено"'),
    ("remain_share_inverted", "itog_text.py", "100.0 * rel / raw", "100.0 * raw / rel"),
    ("remain_sign_change_ignored", "itog_text.py", "if sign_of(rel) != sign_of(raw) or raw == 0:", "if raw == 0:"),
]
KNOWN_ONLY = [("diff_confirmed_at_boundary", "itog_text.py", 'if p < ALPHA else "не подтверждено"', 'if p <= ALPHA else "не подтверждено"')]


@pytest.mark.parametrize("name,fn,old,new", TEXT_MUTANTS, ids=[m[0] for m in TEXT_MUTANTS])
def test_text_mutants_caught_by_known_answers_and_by_check(tmp_path, name, fn, old, new):
    mods, _ = make_mutant(tmp_path, [(fn, old, new)])
    with pytest.raises(AssertionError):
        text_known(mods["itog_text"])
    assert detected(tmp_path, build_mutant(mods))


@pytest.mark.parametrize("name,fn,old,new", KNOWN_ONLY, ids=[m[0] for m in KNOWN_ONLY])
def test_boundary_mutant_caught_by_known_answer(tmp_path, name, fn, old, new):
    mods, _ = make_mutant(tmp_path, [(fn, old, new)])
    with pytest.raises(AssertionError):
        text_known(mods["itog_text"])


def test_pending_counted_as_closed_mutant_caught(tmp_path):
    mods, _ = make_mutant(tmp_path, [("itog_gates.py", 'return not content or content.lower().startswith("pending")', "return not content")])
    with pytest.raises(AssertionError):
        gates_known(mods["itog_gates"])


def test_abandon_ignored_mutant_caught(tmp_path):
    mods, _ = make_mutant(tmp_path, [("itog_gates.py", "return bool(self.evidence) and self.pending == 0 and not self.abandon_open", "return bool(self.evidence) and self.pending == 0")])
    g = mods["itog_gates"].parse_gates("## G1 x\nABANDON: G1 причина\nEVIDENCE: вывод\n")[0]
    assert g.closed and not G.parse_gates("## G1 x\nABANDON: G1 причина\nEVIDENCE: вывод\n")[0].closed


def test_sign_of_delta_mutant_caught_by_check(tmp_path):
    mods, _ = make_mutant(tmp_path, [("itog_base.py", 'return (("+" + s) if sign and x > 0', 'return (("+" + s) if sign and x < 0')])
    assert detected(tmp_path, build_mutant(mods))


def test_verdict_flag_mutant_caught_by_check(tmp_path):
    mods, _ = make_mutant(tmp_path, [("itog_s0.py", "parts.append(f\"{r['id']} {T.flag_word(T.truthy(r['ok']))}", "parts.append(f\"{r['id']} {T.flag_word(not T.truthy(r['ok']))}")])
    assert detected(tmp_path, build_mutant(mods))


def test_honest_text_equals_file_and_check_is_clean():
    assert honest_text() == itog_build.REPORT.read_text(encoding="utf-8")
    assert itog_run.check() == []


def test_substituted_number_in_md_caught(tmp_path):
    text = honest_text()
    assert "М17 full 0,6228" in text
    assert detected(tmp_path, text.replace("М17 full 0,6228", "М17 full 0,6229", 1))


def test_flipped_word_in_md_caught(tmp_path):
    text = honest_text()
    assert "цель по бумагам (М17) достигнута, по годам (D1) не достигнута." in text
    assert detected(tmp_path, text.replace("по годам (D1) не достигнута.", "по годам (D1) достигнута.", 1))
    assert detected(tmp_path, text.replace("цель по бумагам (М17) достигнута", "цель по бумагам (М17) не достигнута", 1))


def test_flipped_better_worse_in_md_caught(tmp_path):
    text = honest_text()
    assert "| лучше |" in text
    assert detected(tmp_path, text.replace("| лучше |", "| хуже |", 1))


def test_flipped_sign_in_md_caught(tmp_path):
    text = honest_text()
    assert "−5,49 %" in text
    assert detected(tmp_path, text.replace("−5,49 %", "+5,49 %", 1))


def test_closed_gates_count_substituted_in_md_caught(tmp_path):
    text = honest_text()
    m = re.search(r"\*\*Гейтов закрыто (\d+) из (\d+)\.\*\*", text)
    assert m and m.group(1) == m.group(2) and int(m.group(1)) == sum(len(G.parse_gates((ROOT / f"docs/plany/xgb/{s}/GATES.md").read_text(encoding="utf-8")))
                                                                      for s in ("h5", "h22", "spec", "razl"))
    assert detected(tmp_path, text.replace(m.group(0), f"**Гейтов закрыто {int(m.group(1)) - 1} из {m.group(2)}.**", 1))


def test_sentence_of_h22_holds_and_equal_calibration_lines_in_result(tmp_path):
    text = honest_text().splitlines()[:8]
    assert text[4].startswith("- h22, на чём держится: доля бутстрап-выборок") and "дата прогноза с наибольшим вкладом" in text[4]
    assert text[5].startswith("- исходная против текущей при одинаковой калибровке") and all(f"h{h} " in text[5] for h in (1, 5, 22))
    assert detected(tmp_path, honest_text().replace("(KL1 у обеих; остаётся", "(KL1 у обеих; знак разницы меняется; остаётся", 1))


def test_number_typed_into_generator_caught_by_scanner(tmp_path):
    mods, d = make_mutant(tmp_path, [("itog_s0.py", "М17 full {dec(fact)},", "М17 full 0,6228,")])
    bad = mods["itog_scan"].scan_all(d)
    assert any("itog_s0.py" in x and "0,6228" in x for x in bad)
    assert itog_scan.scan_all() == []


def test_number_typed_in_percent_and_integer_caught_by_scanner():
    assert itog_scan.scan_source('x = "отклонение −5,49 %"') and itog_scan.scan_source('x = f"строк 39488"')
    assert not itog_scan.scan_source('x = "h22/P1_TOCHKA.csv"') and not itog_scan.scan_source('x = "окно 2017–2025, п. 3.1"')
    assert not itog_scan.scan_source('"""Документ 0,6228."""\nx = 1')


def test_fragment_missing_fails_loudly(tmp_path):
    with pytest.raises(AssertionError, match="не найден"):
        make_mutant(tmp_path, [("itog_text.py", "такого фрагмента нет", "x")])


def sha(paths) -> list[str]:
    return [hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет" for p in paths]


def test_check_and_unknown_flag_write_nothing():
    outs = list(itog_run.outputs())
    before = sha(outs)
    assert itog_run.main(["--check"]) == 0
    for bad in (["--help"], ["--chek"], ["--write", "--check"], [], ["--check", "x"]):
        assert itog_run.main(bad) == 2
    assert sha(outs) == before


def test_check_on_missing_file_reports_and_does_not_create(tmp_path):
    p = tmp_path / "OTCHET_XGB.md"
    bad = itog_run.check({p: honest_text()})
    assert any("файла нет" in x for x in bad) and not p.exists()


def test_generated_commands_match_files_and_list_every_test_file():
    for p, text in itog_cmds.targets().items():
        assert p.read_text(encoding="utf-8") == text
    listed = itog_cmds.pytest_command().split()
    for f in sorted(ROOT.glob("tests/test_gl3v_xgbfix_*.py")) + sorted(ROOT.glob("tests/test_gl3v_lest_xg5_*.py")):
        assert f.relative_to(ROOT).as_posix() in listed
    assert sum(w.startswith("tests/test_gl3v_lest_xg5_") for w in listed) == 5
    assert "tests/test_gl3v_xgbfix_itog_mut.py" in listed and "tests/test_gl3v_xgbfix_itog_known.py" in listed
    sh = (ROOT / "docs/plany/xgb/itog/proverka.sh").read_text(encoding="utf-8")
    assert "XGB ПРОВЕРКА: ЗЕЛЁНАЯ" in sh and "XGB ПРОВЕРКА: КРАСНАЯ" in sh and "exit 1" in sh
    for _, cmd in itog_cmds.commands():
        assert cmd in sh


def test_report_starts_with_eight_result_lines_and_has_all_sections():
    lines = honest_text().splitlines()
    assert len(lines) > 100 and all(x.startswith("- ") for x in lines[:8]) and lines[8] == ""
    assert [x[:5] for x in lines[:3]] == ["- h1:", "- h5:", "- h22"] and all("D1 того же ряда" in x for x in lines[:3])
    for n in range(1, 11):
        assert any(x.startswith(f"## {n}. ") for x in lines), n
