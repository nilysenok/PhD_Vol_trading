"""Тесты листа ИТ-Л4: версия по горизонтам берётся только из `VYBOR_K11.csv`; имена ступеней и форм в код сборщика не вписаны; подмена файла меняет текст; не допущенная или двойная строка — ошибка."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import test_gl3v_xgbtik_st40_helpers as H

from models_v2.gl3v.xgbtik import st40_run as RUN, st40_src as S
from models_v2.gl3v.xgbtik.consts import ROOT

PKG = ROOT / "models_v2/gl3v/xgbtik"


def test_no_stage_names_in_builder_code():
    for p in sorted(PKG.glob("st40_*.py")):
        code = p.read_text(encoding="utf-8")
        assert not re.search(r"T28|T12_28|lxc62|T27|gv100|gv25", code), p.name


def test_form_names_only_as_labels_of_the_two_forms_in_code():
    code = (PKG / "st40_text.py").read_text(encoding="utf-8")
    assert set(re.findall(r"T2[a-z0-9]+", code)) <= {"T2a", "T2v"}


def test_version_is_read_from_the_file(tmp_path):
    src = H.copy_src(tmp_path)
    H.edit(src.path("vybor"), "1;допущена;T28lxc62gv100;T2v", "1;допущена;T28lxc62gv100;T2a")
    new = RUN.build(src)
    t = new[H.MD]
    assert "h1 (ступень `T28lxc62gv100`, форма прогноза `T2a`)" in t and "h1 — T2a; h5 — T2a; h22 — T2a" in t
    assert "форма `T2a`" in new["GIPERPARAMETRY.md"].split("## h5")[0] and "T2v" not in new["GIPERPARAMETRY.csv"].split("\n", 3)[3]


def test_not_admitted_version_is_an_error(tmp_path):
    src = H.copy_src(tmp_path)
    H.edit(src.path("vybor"), "1;допущена;", "1;нет;")
    with pytest.raises(ValueError, match="не допущена"):
        S.version(src)


def test_two_choices_on_one_horizon_is_an_error(tmp_path):
    src = H.copy_src(tmp_path)
    p = src.path("vybor")
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(lines + [lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="два выбора"):
        S.version(src)


def test_missing_horizon_is_an_error(tmp_path):
    src = H.copy_src(tmp_path)
    p = src.path("vybor")
    p.write_text("\n".join(p.read_text(encoding="utf-8").splitlines()[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="горизонты"):
        S.version(src)


def test_version_matches_current_vybor_file():
    v = S.version(H.SRC)
    assert [(v[h]["stupen"], v[h]["forma"]) for h in (1, 5, 22)] == [(r["stupen"], r["forma"]) for r in S.rows(H.SRC.path("vybor"))]
