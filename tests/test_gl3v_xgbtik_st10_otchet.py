"""xgbtik st10: справочные ступени T15_0 и T15j_0 (опора без деревьев) — в полных таблицах с пометкой, в выбор картин А и Б не входят; единые команды st10_*.

Известный ответ: синтетические кандидаты, где справка точнее всех (мера 0) — выбор обязан быть другим; мутанты (копия пакета): справка выпала из списка (обе / одна).
"""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_helpers as H

from test_gl3v_xgbtik_st10_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.xgbtik import consts, otchet_metrika as M0, otchet_odnost as O0, otchet_vybor as V0, st10_ocenka, st10_otchet

HS = (1, 5, 22)
T = {(w, h): 1.0 for w in M0.WINDOWS for h in HS}
NOTE = "справка: опора без деревьев"


def cand(stage: str, fact: float, dev: float) -> V0.Cand:
    return V0.Cand((stage, "exp"), 25, {h: dev for h in HS}, {(w, h): fact for w in M0.WINDOWS for h in HS})


CANDS = [cand("T15_0", 0.90, 0.30), cand("T15j_0", 0.90, 0.30), cand("T13_0", 0.90, 0.30), cand("T15_5", 1.04, 0.31), cand("T12_15", 1.02, 0.32),
         cand("T12_15j", 1.03, 0.33)]


def picks(mod) -> tuple:
    return mod.pick_a(CANDS, T).key[0], {h: c.key[0] for h, c in mod.pick_b(CANDS, T).items()}


def test_reference_stages_in_list_note_and_out_of_selection():
    assert set(O0.SPRAVKA) >= {"T13_0", "T15_0", "T15j_0"}  # круг 4 добавил T16q_0, T16s_0, T16r_0 (тест — test_gl3v_xgbtik_st11_forms)
    assert [O0.note(s) for s in ("T15_0", "T15j_0", "T13_0")] == [NOTE] * 3 and [O0.note(s) for s in ("T15_5", "T12_15", "T15j_5", "T12_15j")] == [""] * 4
    assert picks(O0) == ("T12_15", {1: "T12_15", 5: "T12_15", 22: "T12_15"})


@pytest.mark.parametrize("old,new", [('("T15_0", "T15j_0")', "()"), ('("T15_0", "T15j_0")', '("T15_0",)'), ('("T15_0", "T15j_0")', '("T15j_0",)')])
def test_selection_mutants_caught(tmp_path, old, new):
    bad = picks(H.mod(H.mutant(tmp_path, "otchet_odnost.py", old, new), "otchet_odnost"))
    assert bad != picks(O0) and bad[0] in ("T15_0", "T15j_0")  # справка точнее всех (мера 0) и без фильтра становится выбором


def test_unified_commands_register_stages_and_reject_bad_formy(registered):
    assert st10_otchet.main(["--formy", "T2c30"]) == 2  # --formy только с --otkryt: отказ до любых файлов; ступени круга 3 уже зарегистрированы
    assert all(s in consts.STAGES for s in ("T15_0", "T15_5", "T12_15", "T15j_0", "T15j_5", "T12_15j")) and callable(st10_ocenka.main)
