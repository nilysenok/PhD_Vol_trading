"""tabl круга 7: версии по горизонтам читаются из двух файлов выбора (h1 — картина А из svodka/VYBOR.csv, h5 и h22 — выбранные пары krug_7/VYBOR.csv), в код не зашиты.

Мутанты (копия пакета): h1 берётся из файла круга 7; вместо картины А берётся картина Б; статус `vybrana` не проверяется; версия вписана константой.
Известный ответ — синтетические файлы (`test_gl3v_xgbtik_tabl_k7_helpers`).
"""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_helpers as HH
import test_gl3v_xgbtik_tabl_k7_helpers as K
from test_gl3v_xgbtik_tabl_k7_helpers import k7world  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import tabl_vybor


def read(w, mod=tabl_vybor):
    return mod.read_by_horizon(w["files"]["a"], w["files"]["k7"])


def test_versions_h1_from_picture_a_others_from_krug7(k7world):
    assert read(k7world) == K.VERSIONS


def test_h1_row_in_krug7_file_is_ignored_and_other_status_is_not_chosen(k7world):
    rows = [(1, 1, 1, "vybrana", "TXX", "exp", "0,1", "0,1", "0,1"), (5, 1, 1, "net", "TYY", "exp", "0,1", "0,1", "0,1"),
            (5, 682, 70, "vybrana", *K.VERSIONS[5], "0,3799", "0,6726", "0,3726"), (22, 770, 225, "vybrana", *K.VERSIONS[22], "0,5109", "0,7795", "0,4491")]
    K.write_choice(k7world["tmp"], k7=rows)
    assert read(k7world) == K.VERSIONS


def test_missing_horizon_and_double_choice_fail(k7world):
    K.write_choice(k7world["tmp"], k7=[(5, 1, 1, "vybrana", *K.VERSIONS[5], "0,1", "0,1", "0,1")])
    with pytest.raises(ValueError, match="нет версии для горизонтов"):
        read(k7world)
    two = [(5, 1, 1, "vybrana", *K.VERSIONS[5], "0,1", "0,1", "0,1"), (5, 1, 1, "vybrana", "T7_6", "T2p", "0,1", "0,1", "0,1")]
    K.write_choice(k7world["tmp"], k7=two)
    with pytest.raises(ValueError, match="несколько выбранных пар"):
        read(k7world)


def test_version_follows_the_files_not_the_code(k7world):
    a = [("A", h, "T12_15", "T2p", "0,3") for h in (1, 5, 22)]
    k7 = [(5, 1, 1, "vybrana", "T12_20v10", "T2a", "0,1", "0,1", "0,1"), (22, 1, 1, "vybrana", "T19u50", "T2b", "0,1", "0,1", "0,1")]
    K.write_choice(k7world["tmp"], a=a, k7=k7)
    assert read(k7world) == {1: ("T12_15", "T2p"), 5: ("T12_20v10", "T2a"), 22: ("T19u50", "T2b")}


def scenario(w, m):
    rows = [(1, 1, 1, "vybrana", "TXX", "exp", "0,1", "0,1", "0,1"), (5, 1, 1, "net", "TYY", "exp", "0,1", "0,1", "0,1"),
            (5, 682, 70, "vybrana", *K.VERSIONS[5], "0,3799", "0,6726", "0,3726"), (22, 770, 225, "vybrana", *K.VERSIONS[22], "0,5109", "0,7795", "0,4491")]
    K.write_choice(w["tmp"], k7=rows)
    assert read(w, m) == K.VERSIONS


def scenario_a(w, m):
    """Файл картин: у А своя версия h1, у Б — другая; результат — версия А."""
    K.write_choice(w["tmp"], a=[("A", h, "T12_15", "T2p", "0,3") for h in (1, 5, 22)] + [("B", h, "T7_6", "T2a", "0,4") for h in (1, 5, 22)])
    assert read(w, m)[1] == ("T12_15", "T2p")


MUTANTS = [("(a.get(h) if h == H1 else k7.get(h))", "(k7.get(h) or a.get(h))", scenario),  # h1 из файла круга 7
           ('r["kartina"] == KARTINA', 'r["kartina"] != KARTINA', scenario_a),  # картина Б вместо А
           ('r["status"] == "vybrana"', 'r["status"] != ""', scenario),  # статус не проверяется
           ("(a.get(h) if h == H1 else k7.get(h))", '(("T12_18gp12", "T2c30") if h == H1 else k7.get(h))', scenario_a)]  # версия h1 вписана константой


@pytest.mark.parametrize("old,new,sc", MUTANTS)
def test_mutants_are_caught(k7world, tmp_path, old, new, sc):
    sc(k7world, tabl_vybor)  # на настоящем пакете проходит
    mod = HH.mod(HH.mutant(tmp_path, "tabl_vybor.py", old, new), "tabl_vybor")
    assert K.killed(sc, k7world, mod)
