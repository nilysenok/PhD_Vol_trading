"""Тесты листа GL2: известный ответ и подложенные ошибки (мутации в тексте-копии, диск не меняется)."""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abl_check  # noqa: E402
import build  # noqa: E402
import harj_check  # noqa: E402
import inputs_check  # noqa: E402
import k1_check  # noqa: E402
import lib  # noqa: E402
import numbers_check  # noqa: E402
import untouched_check  # noqa: E402
import upr_check  # noqa: E402
import versions_check  # noqa: E402

DOC = open(lib.GL2 + "CH2_MODELI_R12.md", encoding="utf-8").read()
ROWS = list(csv.DictReader(open(lib.GL2 + "CH2_BYLO_STALO.csv", encoding="utf-8", newline="")))


def mutate(old, new, count=1):
    assert old in DOC, old
    return DOC.replace(old, new, count)


# ---- честный путь ------------------------------------------------------------------------------
def test_honest_all_green():
    assert versions_check.check(DOC)[1] == []
    assert upr_check.check(DOC)[1] == []
    assert abl_check.check(DOC)[1] == []
    ok, tot, miss, forb, inh = k1_check.check(DOC)
    assert (ok, tot, miss, forb, inh) == (6, 6, [], [], [])
    n, nosrc, bad = numbers_check.check(DOC, ROWS)
    assert nosrc == [] and bad == []
    assert inputs_check.check() == []


# ---- известный ответ ---------------------------------------------------------------------------
def test_reg_known_answer_status_and_format():
    R = lib.Reg()
    assert R.n("a", 0.123456, 4, "FIX/FIX_h1.json", "x", was=0.1235, was_src="s") == "0,1235"
    assert R.rows[0]["статус"] == "не изменилось"
    R.n("b", 2.0, 0, "FIX/FIX_h1.json", "x", was=3.0, was_src="s")
    assert R.rows[1]["статус"] == "изменилось"
    R.n("c", 1.0, 0, "FIX/FIX_h1.json", "x")
    assert R.rows[2]["статус"].startswith("нет источника")


def test_numbers_in_ignores_structure_only():
    assert lib.numbers_in("## 2.3. Заголовок\nh = 5, 2017–2021, R12, UPR8, 0,25 и 14") == ["0,25", "14"]


def test_hj22_exact_and_simple_coincide_known():
    e = lib.pick(22, "HAR-J", "exact")
    assert len(e) == 1 and e[0]["recommended"] and e[0]["series_id"] == "UPR8.HJ22.N1"
    assert lib.pick(22, "HAR-J", "simple") == []


# ---- мутации ------------------------------------------------------------------------------------
def test_mut_versions_inputs_changed_caught():
    bad = versions_check.check(mutate("| 25 | 0,2836 |", "| 26 | 0,2836 |"))[1]
    assert bad and "входов" in bad[0]


def test_mut_versions_m17_changed_caught():
    assert versions_check.check(mutate("0,3739 | 20 / 0,3739", "0,3749 | 20 / 0,3739"))[1]


def test_mut_versions_recommended_flag_caught():
    assert versions_check.check(mutate("| h = 1 | простая | да |", "| h = 1 | простая | нет |"))[1]


def test_mut_harj_formula_dropped_caught(monkeypatch):
    f = dict(build.FORMULA)
    f.pop("T1c10.E1")
    monkeypatch.setattr(build, "FORMULA", f)
    n, wf, nosrc, bad = harj_check.check()
    assert nosrc == ["T1c10.E1"] and wf == n - 1


def test_mut_harj_kl_contradiction_caught(monkeypatch):
    f = dict(build.FORMULA)
    f["T1c10.E1"] = f["T1c10.E1"].replace("калибровка КЛ", "без дополнений")
    monkeypatch.setattr(build, "FORMULA", f)
    assert harj_check.check()[3]


def test_mut_upr_loss_changed_caught():
    bad = upr_check.check(mutate("| 0,28 | 0,50 |", "| 0,38 | 0,50 |"))[1]
    assert bad and "потеря" in bad[0]


def test_mut_upr_dimension_changed_caught():
    assert upr_check.check(mutate("исключение дневного члена", "сокращение набора признаков"))[1]


def test_mut_upr_winner_dropped_caught():
    assert upr_check.check(mutate("| LightGBM | h = 1 | дальнейшее упрощение не принято |", "| LightGBM | h = 1 | сокращение числа деревьев |"))[1]


def test_mut_abl_class_swapped_caught():
    bad = abl_check.check(mutate("| без признака r5 | кандидат на исключение |", "| без признака r5 | необходима |"))[1]
    assert bad


def test_mut_abl_row_dropped_caught():
    lines = DOC.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("| без признака r22 |"))
    del lines[i]
    assert abl_check.check("\n".join(lines))[1]


def test_mut_abl_caveat_removed_caught():
    d = DOC.replace("релизу R11", "релизу выпуска").replace("HS22ss", "HS22x")
    bad = abl_check.check(d)[1]
    assert any("оговорки" in b for b in bad)


def test_mut_k1_subsection_removed_caught():
    d = DOC.replace("## 2.7. Механический компонент цели (K1)", "## 2.7. Дивиденды (K1)")
    assert k1_check.check(d)[2]


def test_mut_k1_in_hybrid_phrase_caught():
    d = DOC + "\nK1 входит в гибрид и улучшает прогноз.\n"
    assert k1_check.check(d)[3]


def test_mut_k1_forecast_improvement_phrase_caught():
    d = DOC + "\nK1 даёт улучшение прогноза волатильности.\n"
    assert k1_check.check(d)[3]


def test_mut_k1_control_row_removed_caught():
    d = DOC.replace("гибрид + K1 против модели + K1s", "гибрид против модели")
    assert k1_check.check(d)[2]


def test_mut_numbers_literal_number_caught():
    n, nosrc, bad = numbers_check.check(DOC + "\nНовая точность 0,9999.\n", ROWS)
    assert nosrc == ["0,9999"]


def test_mut_numbers_wrong_source_value_caught():
    rows = [dict(r) for r in ROWS]
    rows[0]["значение_исходное"] = "0.99999"
    assert numbers_check.check(DOC, rows)[2]


def test_mut_numbers_sha_changed_caught():
    rows = [dict(r) for r in ROWS]
    rows[3]["sha256_16"] = "0" * 16
    assert numbers_check.check(DOC, rows)[2]


def test_mut_numbers_shown_not_equal_source_caught():
    rows = [dict(r) for r in ROWS]
    i = next(k for k, r in enumerate(rows) if r["вывод"] == "нет" and "," in r["стало"])
    rows[i]["стало"] = "9,9999"
    assert numbers_check.check(DOC, rows)[2]


def test_mut_inputs_pin_changed_caught(monkeypatch):
    p = dict(lib.PIN)
    k = next(iter(p))
    p[k] = "0" * 16
    monkeypatch.setattr(lib, "PIN", p)
    assert inputs_check.check()


def test_mut_untouched_snapshot_detects_write(tmp_path, monkeypatch):
    monkeypatch.setattr(lib, "GL2", str(tmp_path) + "/")
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    s1 = untouched_check.snapshot()
    (tmp_path / "a.txt").write_text("y", encoding="utf-8")
    s2 = untouched_check.snapshot()
    assert s1 != s2


def test_mut_build_check_detects_stale_file(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "GL2", str(tmp_path) + "/")
    for n in ("CH2_MODELI_R12.md", "CH2_MODELI_ORIG.md", "CH2_BYLO_STALO.csv", "CH2_SOURCES.csv"):
        (tmp_path / n).write_text("устарело", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["build.py", "--check"])
    with pytest.raises(SystemExit) as e:
        build.main()
    assert e.value.code == 1
    assert (tmp_path / "CH2_MODELI_R12.md").read_text(encoding="utf-8") == "устарело"   # --check не пишет


def test_no_forbidden_symbols_in_scripts():
    """Скрипты листа не используют запрещённые приёмы задания."""
    here = os.path.dirname(os.path.abspath(__file__))
    for n in os.listdir(here):
        if n.endswith(".py") and n != os.path.basename(__file__):
            t = open(os.path.join(here, n), encoding="utf-8").read()
            assert "<<'" not in t and "python3 -c" not in t
