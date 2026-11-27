"""Р3-M17ALL: SVOD — толкования (25), (29), строка HAR-C, статус «ждёт проверки», колонка «С калибровкой», активные расчёты из журнала."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.svod import build, data, known, render  # noqa: E402


def probs_of(mutate=None) -> list:
    t, s, o, src = copy.deepcopy(known.synth())
    if mutate:
        mutate(t, s, o, src)
    return data.assemble(t, s, o, src, known._exists)[2]


def pick(rows, model, h=None):
    return known._pick(rows, model, h)


def test_known_answers_and_all_mutants_pass():
    assert known.run() == 0


def test_target_needs_verified_check_per_29():
    ok = lambda t, s, o, src: pick(s, "HAR-J", 1).update({"статус": "таргет достигнут", "статус проверки": known.OK_CHECK})  # noqa: E731
    assert probs_of(ok) == []
    for chk in ("—", "независимая проверка есть только для dev", "воспроизведено; ждёт проверки"):
        bad = lambda t, s, o, src, c=chk: pick(s, "HAR-J", 1).update({"статус": "таргет достигнут", "статус проверки": c})  # noqa: E731
        assert any("без независимой проверки" in p for p in probs_of(bad)), chk


def test_waits_status_forms():
    good = lambda t, s, o, src: pick(s, "XGBoost", 5).update({"статус": "результат получен, ждёт проверки"})  # noqa: E731
    assert probs_of(good) == []
    for st in ("результат получен, ждёт кого-то", "таргет достигнут, ждёт проверки", "результат получен,ждёт проверки"):
        bad = lambda t, s, o, src, v=st: pick(s, "XGBoost", 5).update({"статус": v})  # noqa: E731
        assert any("вне восьми слов" in p for p in probs_of(bad)), st


def test_harc_is_separate_row_and_does_not_change_har_j():
    t, s, o, src = known.synth()
    lines, _, probs = data.assemble(t, s, o, src, known._exists)
    assert probs == []
    j5 = next(x for x in lines if x.model == "HAR-J" and x.h == 5)
    c5 = next(x for x in lines if x.model == data.HARC)
    assert j5.cur_key == "t1_final" and c5.cur_key == "T1-C3-HARC-F" and c5.h == 5
    assert j5.status == "результат получен" and c5.status == "результат получен, ждёт Р3-HARC"
    assert [x.model for x in lines].count(data.HARC) == 1


def test_real_svod_has_no_target_without_verification_and_haj5_is_final():
    text, probs, _ = build.collect()
    assert probs == [] and text is not None
    rows = [l for l in text.split("\n") if l.startswith("| ") and "| h=" in l]
    for r in rows:
        if r.rstrip().endswith("| таргет достигнут |"):
            assert "воспроизведено" in r and "ждёт" not in r
    har5 = next(r for r in rows if r.startswith("| HAR-J | h=5 |"))
    assert "| результат получен |" in har5 and "| ждёт Р3-КАЛ |" in har5
    harc = next(r for r in rows if r.startswith("| HAR-C (модификация HAR-J) | h=5 |"))
    assert harc.rstrip().endswith("| результат получен, ждёт Р3-HARC |")


def test_columns_follow_zh313_p14_order():
    h = render.HEAD_GENERAL
    order = [h[i] for i in (2, 3, 5, 7, 8, 9, 10, 11)]
    assert order[0].startswith("Диссертация") and order[1].startswith("Воспроизведение") and order[2].startswith("Текущий результат: full 2017")
    assert order[3].startswith("С калибровкой") and order[4].startswith("Простая версия") and order[5].startswith("Цель")
    assert order[6] == "Статус проверки" and order[7] == "Статус завершения"


def journal(tmp_path, rows) -> Path:
    head = "task_id,pid,started_at,git_rev,dirty,model,h,resources,status,out_path,rc,ended_at,cmd\n"
    p = tmp_path / "Z.csv"
    p.write_text(head + "".join(f"{t},{pid},t,r,да,{m},{h},res,{st},o,,,c\n" for t, pid, m, h, st in rows), encoding="utf-8")
    return p


def test_active_from_journal_last_event_wins_and_dead_pid_marked(tmp_path):
    p = journal(tmp_path, [("A", 1, "GARCHS", 1, "running"), ("A", 1, "GARCHS", 1, "ok"), ("B", 2, "XGB-x", 5, "running"),
                           ("C", 3, "LGB", 22, "running"), ("D", 4, "none", 0, "running")])
    act, extra = build.active(p, alive=lambda pid: pid != 3)
    assert "GJR-GARCH" not in act  # A завершён: последняя строка — ok
    assert act["XGBoost"] == "B (pid 2, h=5)" and act["LightGBM"] == "C (pid 3, h=22; процесс пропал)"
    assert "D (pid 4" in extra  # не привязан к модели — отдельной строкой


def test_active_without_journal_and_in_check_normalization(tmp_path):
    assert build.active(tmp_path / "нет.csv") == (None, "")
    t, s, o, src = known.synth()
    lines, och, _ = data.assemble(t, s, o, src, known._exists)
    a = render.document(lines, och, "t", {"GRU": "X (pid 1, h=1)"}, "Не привязанные к модели: q")
    b = render.document(lines, och, "t", {"GRU": "другое"}, "")
    assert a != b and render.normalize(a) == render.normalize(b)  # снимок журнала в `--check` не сравнивается
    c = a.replace("0,420", "0,421")
    assert render.normalize(a) != render.normalize(c)  # числа сравниваются


def test_owner_mapping():
    assert build.owner("GARCHS") == "GJR-GARCH" and build.owner("lstm-v") == "LSTM" and build.owner("none") is None
    assert build.owner("XGBU") == "XGBoost" and build.owner("LGBF3") == "LightGBM"


@pytest.mark.parametrize("cmd", [build.cmd_check])
def test_real_check_is_green(cmd):
    assert cmd() == 0
