"""xgbtik st12 (круг 5, Т17): справки T17l_0, T17p_0, T17o_0 в `otchet_odnost.SPRAVKA` (в выбор картин не входят), единые команды dev-оценки и отчёта (обёртки над st11).

Справки точнее всех (мера 0) в выбор не вошли; мутанты: справки выпали из списка (все три и по одной). Обёртка отчёта подменяет регистратор `st11_otchet` на `st12_register_all`
(имена круга 5 + десять форм); обёртка оценки регистрирует имена круга 5 до `st11_ocenka.main`; прежние справки остались.
"""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_helpers as H
from test_gl3v_xgbtik_st11_forms import M0, OD, V0  # noqa: F401
from test_gl3v_xgbtik_st12_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.xgbtik import consts, otchet_vybor, st11_forms, st11_ocenka, st11_otchet, st12_ocenka, st12_otchet, st12_stages

NEW0 = ("T17l_0", "T17p_0", "T17o_0")
OLD = {"T13_0", "T15_0", "T15j_0", "T16q_0", "T16s_0", "T16r_0"}


def picks(mod) -> tuple:
    hs = (1, 5, 22)
    t = {(w, h): 1.0 for w in M0.WINDOWS for h in hs}

    def cand(stage, fact, dev):
        return V0.Cand((stage, "exp"), 25, {h: dev for h in hs}, {(w, h): fact for w in M0.WINDOWS for h in hs})

    cs = [cand(s, 0.90, 0.30) for s in NEW0 + ("T16s_0", "T15_0", "T13_0")] + [cand("T17p_5", 1.04, 0.31), cand("T12_17p", 1.02, 0.32), cand("T12_17o", 1.03, 0.33)]
    return mod.pick_a(cs, t).key[0], {h: c.key[0] for h, c in mod.pick_b(cs, t).items()}


def test_new_reference_stages_in_list_note_and_out_of_selection():
    assert set(OD.SPRAVKA) == OLD | set(NEW0) | {"T12_17o_d", "T12_17o_d5"} | {"T18g_0", "T18gp_0"}  # T12_17o_d* — сверка X-017 (st13); T18g_0, T18gp_0 — круг 6 (st14)
    assert [OD.note(s) for s in NEW0] == ["справка: опора без деревьев"] * 3
    assert [OD.note(s) for s in ("T17l_5", "T12_17l", "T17p_5", "T12_17p", "T17o_5", "T12_17o")] == [""] * 6
    assert picks(OD) == ("T12_17p", {1: "T12_17p", 5: "T12_17p", 22: "T12_17p"})  # справки точнее всех (мера 0) в выбор не вошли


@pytest.mark.parametrize("new", ["", ' + ("T17p_0", "T17o_0")', ' + ("T17l_0", "T17o_0")', ' + ("T17l_0", "T17p_0")'])
def test_selection_mutants_caught(tmp_path, new):
    bad = picks(H.mod(H.mutant(tmp_path, "otchet_odnost.py", ' + ("T17l_0", "T17p_0", "T17o_0")', new), "otchet_odnost"))
    assert bad != picks(OD) and (bad[0] in NEW0 or any(v in NEW0 for v in bad[1].values()))


def test_report_wrapper_installs_st12_registrar_and_registers_names_and_ten_forms(registered, monkeypatch):
    monkeypatch.setattr(st11_otchet, "st11_register_all", st11_otchet.st11_register_all)
    assert st12_otchet.main(["--formy", "T2c15"]) == 2  # отказ по формам (--formy без --otkryt): ничего не открыто
    assert st11_otchet.st11_register_all is st12_otchet.st12_register_all
    for s in list(st12_stages.ST12):
        consts.STAGES.pop(s, None)
    st12_otchet.st12_register_all()
    assert all(s in consts.STAGES for s in st12_stages.ST12) and len(st11_forms.FORMS10) == 10
    from models_v2.gl3v.xgbtik import ocenka
    assert tuple(ocenka.FORMS) == st11_forms.FORMS10 and otchet_vybor.n_inputs("T17p_5") == 25


def test_ocenka_wrapper_registers_round5_before_st11_main(registered, monkeypatch):
    seen = {}
    monkeypatch.setattr(st11_ocenka, "main", lambda argv=None: seen.update(names=[s in consts.STAGES for s in st12_stages.ST12], argv=argv))
    for s in list(st12_stages.ST12):
        consts.STAGES.pop(s, None)
    st12_ocenka.main(["--stupen", "T17l_0"])
    assert seen == {"names": [True] * 9, "argv": ["--stupen", "T17l_0"]}
