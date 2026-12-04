"""tabl: версия проекта (картина А из VYBOR.csv или явно, имена файлов) и форма прогноза (доля c и s² — из кода форм, зонд)."""
from __future__ import annotations

import csv

import pytest
import test_gl3v_xgbtik_tabl_helpers as H
from test_gl3v_xgbtik_tabl_helpers import world  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import tabl_forma, tabl_run, tabl_vybor

KW = ("root", "vybor", "general", "grids", "forms", "out")


def test_version_from_vybor_picture_a_not_b(world):
    H.write_vybor(world["vybor"], a=("T6_13_a", "T2b"), b=("T12_15", "T2p"))
    assert tabl_vybor.read_version(world["vybor"]) == ("T6_13_a", "T2b")
    assert tabl_vybor.resolve(None, None, world["vybor"]) == ("T6_13_a", "T2b", False)


def test_version_picture_a_must_be_single(world):
    with open(world["vybor"], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(("kartina", "h", "stupen", "forma"))
        w.writerows([("A", 1, "T12_15", "T2p"), ("A", 5, "T12_15", "T2p"), ("A", 22, "T7_6", "T2p")])
    with pytest.raises(ValueError, match="разные версии"):
        tabl_vybor.read_version(world["vybor"])


def test_version_needs_both_or_none(world):
    with pytest.raises(ValueError, match="вместе"):
        tabl_vybor.resolve("T12_15", None, world["vybor"])
    assert tabl_vybor.resolve("T12_15", "T2a", world["vybor"]) == ("T12_15", "T2a", True)


def test_explicit_version_files_have_suffix_and_vybor_files_do_not(world):
    sfx = {p.name for p in tabl_run.build("T12_15", "T2p", True, **{k: world[k] for k in KW})}
    plain = {p.name for p in tabl_run.build("T12_15", "T2p", False, **{k: world[k] for k in KW})}
    assert all("__T12_15_T2p" in n for n in sfx) and not any("__" in n for n in plain)


def test_header_names_version_and_source(world):
    H.write_vybor(world["vybor"], a=("T12_15", "T2p"))
    md = H.build(world, explicit=False)["TABL_GIPERPARAMETRY_TIK.md"]
    assert "ступень `T12_15`, форма прогноза `T2p`; источник выбора — картина А в `svodka/VYBOR.csv`" in md and "VYBOR.csv" in md.split("## Таблица")[0]


def test_form_description_comes_from_table_and_unknown_form_fails():
    d = tabl_forma.describe("T2b", H.FORMS)
    assert d["c"] == 0.5 and d["s2_col"] == "s2_val" and "вне выборки" in d["s2_text"]
    assert tabl_forma.describe("exp", H.FORMS)["formula"] == "exp(ŷ)"
    with pytest.raises(ValueError, match="неизвестна"):
        tabl_forma.describe("T2zzz", H.FORMS)


def test_forms_probe_reads_code_of_forms():
    p = tabl_forma.probe()
    assert p["exp"] == (0.0, None) and p["T2p"] == (0.25, "s2_tr") and p["T2a"] == (0.5, "s2_tr")
    assert p["T2b"] == (0.5, "s2_val") and p["T2v"] == (0.5, "s2_v") and p["T2c35"] == (0.35, "s2_tr")
