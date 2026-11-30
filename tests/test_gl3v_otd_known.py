"""Р6-OTD: известный ответ на синтетическом корне и мутанты генератора таблиц отчёта (Ж-318 п. 4–6)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import build, harj, known, known_root, render, t1  # noqa: E402
from models_v2.gl3v.otd.src import OtdError  # noqa: E402


@pytest.fixture()
def root(tmp_path):
    known_root.make(tmp_path)
    return tmp_path


def written(root):
    assert build.cmd_write(root) == 0
    assert build.cmd_check(root) == 0
    return root / build.OUT_REL


def test_known_answer_on_synthetic_root(root):
    assert known.check_answers(build.outputs(root)) == []


def test_check_known_cli_passes():
    assert known.run() == 0


def test_check_ok_after_write_and_no_dir_created_before_write(root):
    assert build.cmd_check(root) == 1
    assert not (root / build.OUT_REL).exists()  # --check ничего не создаёт
    written(root)


def test_every_module_at_most_300_lines():
    for p in (ROOT / "models_v2/gl3v/otd").glob("*.py"):
        assert len(p.read_text(encoding="utf-8").split("\n")) <= 301, p.name


def test_head_line_compared_by_format_only(root):
    out = written(root)
    p = out / "OTD_T1.md"
    txt = p.read_text(encoding="utf-8")
    p.write_text(txt.replace("Код: git нет git", "Код: git " + "ab" * 20), encoding="utf-8")
    assert build.cmd_check(root) == 0  # другой HEAD — не расхождение
    p.write_text(txt.replace("Код: git нет git", "Код: git " + "ab" * 20).replace("Статус: **разработка", "Статус: **готово"), encoding="utf-8")
    assert build.cmd_check(root) == 1


def test_header_has_status_inputs_and_code(root):
    md = (written(root) / "OTD_HYB.md").read_text(encoding="utf-8")
    assert "разработка, после аудита" in md and "Входы (sha256" in md and "Код: git" in md and "KARTA.csv" in md


# --- мутанты -------------------------------------------------------------------------------------------------
def test_mutant_substituted_number_in_csv_is_caught(root):
    p = written(root) / "OTD_T1.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("0,3100", "0,3101", 1), encoding="utf-8")
    assert build.cmd_check(root) == 1


def test_mutant_reserve_signed_as_hybrid_in_file_is_caught(root):
    """R8, (114): у гибрида канал блока `hybrid`, резерва нет. Мутант: в файле таблицы 1 подпись канала заменена «резервом»."""
    p = written(root) / "OTD_T1.md"
    txt = p.read_text(encoding="utf-8")
    assert "T4C8H" in txt and "резерв = " not in txt
    p.write_text(txt.replace("T4C8H", "резерв = T4C8H", 1), encoding="utf-8")
    assert build.cmd_check(root) == 1


def test_lint_refuses_reserve_or_missing_channel_in_hybrid_row():
    ok = ["Гибрид", "5", "0,762 (печать)", "0,6168 (T4C8H5.F; P5½)", "T4C8H5.F: P5½ = ...", "—", "0,600", "горизонт завершён, цель не достигнута"]
    t1.lint([ok])  # честная строка проходит
    for i, bad in ((3, "0,6168 (резерв = HAR-C)"), (4, "резерв = HAR-C: ..."), (4, "HAR-C: без канала"), (7, "резерв, не достижение гибрида")):
        with pytest.raises(OtdError):
            t1.lint([ok[:i] + [bad] + ok[i + 1:]])


def test_mutant_reserve_signed_as_achievement_in_generator_is_refused(root, monkeypatch):
    written(root)
    orig = t1._hybrid
    monkeypatch.setattr(t1, "_hybrid", lambda *a, **k: [r[:7] + ["резерв, достижение гибрида"] for r in orig(*a, **k)])
    with pytest.raises(OtdError):
        build.outputs(root)
    assert build.cmd_check(root) == 1


def test_mutant_best_and_simple_swapped_is_caught(root, monkeypatch):
    written(root)
    orig = t1.roles

    def swapped(fix, model, h):
        r = orig(fix, model, h)
        return {**r, "exact": r["simple"] or r["exact"], "simple": r["exact"] if r["simple"] else None}

    monkeypatch.setattr(t1, "roles", swapped)
    assert known.check_answers(build.outputs(root))  # известный ответ нарушен
    assert build.cmd_check(root) == 1


def test_mutant_best_and_simple_columns_swapped_in_file_is_caught(root):
    p = written(root) / "OTD_T1.csv"
    txt = p.read_text(encoding="utf-8")
    a, b = "HJ-EX: 0,3100 (KL1, входов 25)", "HJ-S: 0,3200 (KL1, входов 5)"
    p.write_text(txt.replace(a, "@").replace(b, a).replace("@", b, 1), encoding="utf-8")
    assert build.cmd_check(root) == 1


@pytest.mark.parametrize("ids", [set(), {"HJ-S", "HJ-EX", "OLD-RV", "OLD-RV2"}])
def test_mutant_harrv_labeled_harj_is_refused(root, monkeypatch, ids):
    monkeypatch.setattr(harj, "harrv_ids", lambda spec: ids)
    with pytest.raises(OtdError):
        build.outputs(root)
    assert build.cmd_write(root) == 1 and not (root / build.OUT_REL).exists()


def test_mutant_harrv_label_in_file_is_caught(root):
    p = written(root) / "OTD_HARJ.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("нет (HAR-RV)", "да", 1), encoding="utf-8")
    assert build.cmd_check(root) == 1


def test_real_check_writes_nothing_and_writing_check_mutant_is_detected(root):
    written(root)
    before = known.tree_hash(root)
    assert build.cmd_check(root) == 0 and known.tree_hash(root) == before

    def writing_check(r):  # мутант: «проверка», которая пересобирает файлы
        (r / build.OUT_REL / "OTD_T1.csv").write_text("x", encoding="utf-8")
        return 0

    writing_check(root)
    assert known.tree_hash(root) != before


def test_unknown_flag_refuses_without_write(capsys):
    d = ROOT / "docs/otchety/gl3v/OTD"
    before = known.tree_hash(d)
    for argv in (["--help"], ["--chek"], ["--write", "--check"], []):
        assert build.main(argv) == 2
    assert known.tree_hash(d) == before


def test_missing_source_refuses_before_any_write(root):
    (root / "docs/otchety/gl3v/KAL/KAL_OSN.csv").unlink()
    assert build.cmd_write(root) == 1 and not (root / build.OUT_REL).exists()


def test_header_text_not_a_number_source(root):
    assert render.norm("Код: git " + "0" * 40) == render.norm("Код: git нет git")
