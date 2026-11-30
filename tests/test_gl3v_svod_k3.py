"""Р3-SV3: сводка по Ж-313 п. 14 (калибровка по (30), FIX_READY, VERIFY_R3_SIMP, разделы) и рисунок «без калибровки / с калибровкой / цель»."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.fig import kalfig  # noqa: E402
from models_v2.gl3v.svod import build, data, ext, known_k3  # noqa: E402


def test_known_answers_and_mutants_of_third_round():
    bad: list = []
    known_k3.check(bad)
    assert bad == []


def test_real_svod_is_buildable_with_calibration_column():
    text, probs, _ = build.collect()
    assert probs == [] and text is not None
    rows = {(r.split("|")[1].strip(), r.split("|")[2].strip()): r for r in text.split("\n") if r.startswith("| ") and "| h=" in r}
    st5 = rows[("HAR-J", "h=5")].rstrip().rsplit(" | ", 1)[-1]
    st22 = rows[("HAR-J", "h=22")].rstrip().rsplit(" | ", 1)[-1]
    assert "(КЛ1) ≤ цели" in rows[("HAR-J", "h=5")] and st5.startswith("зафиксирован, таргет достигнут (FIX_h5, коммит ")
    # h22: статус «таргет достигнут» стоит ровно тогда, когда значение с принятой калибровкой ≤ цели (R8: HAR-J h22 0,914 > цели; R9: точная T1c10.J1b 0,892 ≤ 0,900) — по самой строке, не по выпуску
    c22 = rows[("HAR-J", "h=22")].split("|")[8]
    assert ("≤ цели" in c22) != ("> цели" in c22)
    assert st22.startswith("зафиксирован, таргет достигнут (FIX_h22, коммит ") if "≤ цели" in c22 else (st22.startswith("зафиксирован (FIX_h22, коммит ") and "таргет" not in st22)
    assert "ждёт Р3-КАЛ" not in text.split("## Окончательно закрыто")[0].split("| Модель | Горизонт")[1].split("Пояснения")[0]
    for sec in ("## Окончательно закрыто", "## Процессы", "## Чем заняты кодеры", "## Таблица управления работой"):
        assert sec in text


def test_every_target_status_uses_calibrated_value_and_checks():
    text, _, _ = build.collect()
    reached = [x for x in text.split("\n") if x.startswith("| ") and "| h=" in x and "таргет достигнут" in x.rstrip().rsplit(" | ", 1)[-1]]
    assert reached
    for r in reached:
        assert "воспроизведено" in r and "> цели" not in r.split("|")[8]


def test_missing_fix_and_verify_files_do_not_crash(tmp_path):
    fx, probs, files = ext.read_fix(tmp_path)
    assert probs == [] and files == [] and all(str(v).startswith("ждёт Р3-") for v in fx.values())
    assert ext.read_simple_verify(tmp_path)[0] == ext.SIMPLE_WAIT


def test_fig_kal_equals_tables_and_mutation_in_csv_is_caught(tmp_path):
    assert kalfig.problems() == []
    rs = kalfig.rows()
    assert len(rs) == 21 and sum(r["M17_with"] is None for r in rs) == 3  # у гибрида full нет
    assert all(abs(r["M17_with"] - r["M17_without"]) < 1e-5 for r in rs if r["kl"] == "KL0")
    out = tmp_path / "FIG"
    kalfig.write(out)
    assert kalfig.problems(out) == []
    p = out / "fig_kal.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("HAR-J,5,t1_final,KL1,0.762", "HAR-J,5,t1_final,KL1,0.763"), encoding="utf-8")
    assert any("не совпадает" in b for b in kalfig.problems(out))


def test_fig_kal_targets_come_from_tseli():
    by = {(r["model"], r["h"]): r for r in kalfig.rows()}
    assert by[("HAR-J", 5)]["target"] is not None and by[("GJR-GARCH", 1)]["target"] is None
    assert data.MODELS[0] == "GJR-GARCH"
