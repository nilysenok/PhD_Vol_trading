"""Тесты чисел описания ИТ-Л4: независимый пересчёт из csv (`st40_check.numbers`) находит каждое число в тексте; подмена источника меняет текст; мутант «число вписано руками и расходится с источником» пойман."""
from __future__ import annotations

import re

import test_gl3v_xgbtik_st40_helpers as H

from models_v2.gl3v.xgbtik import st40_check as CHK, st40_res as RES, st40_run as RUN, st40_src as S, st40_tabl as TB
from models_v2.gl3v.xgbtik.consts import ROOT


def test_all_checked_numbers_of_the_text_are_in_sources():
    assert CHK.numbers(H.text(), H.SRC) == []


def test_checker_is_not_vacuous_it_looks_at_many_numbers():
    t = H.text()
    assert CHK.numbers("", H.SRC) and len(CHK.numbers("", H.SRC)) > 150
    assert t.count("0,377919") >= 2


def test_mutant_hand_typed_number_in_table_is_caught():
    t = H.text().replace("0,269554", "0,269000")
    miss = CHK.numbers(t, H.SRC)
    assert any("VYBOR h1" in m for m in miss) and any("PERIOD2" in m for m in miss), miss


def test_mutant_builder_prints_number_different_from_source_is_caught(monkeypatch):
    """Сборщик «знает» своё число (вписано руками): версия h1 с тестом 2019, отличным от файла, — сверка с файлом это находит."""
    real = S.version

    def fake(src):
        v = real(src)
        v[1] = {**v[1], "t2019": 0.269}
        return v
    for mod in (S, RUN, TB, RES):
        if hasattr(mod, "version"):
            monkeypatch.setattr(mod, "version", fake)
    t = RUN.build(H.SRC)[H.MD]
    assert "0,269000" in t
    miss = CHK.numbers(t, H.SRC)
    assert any("VYBOR h1 строка таблицы 5.2" in m for m in miss) and any("цели h1 test2019" in m for m in miss), miss


def test_mutant_hand_typed_margin_is_caught():
    t = H.text().replace("Запас по тесту 2019 на h1 — 0,17 %", "Запас по тесту 2019 на h1 — 0,20 %")
    assert any("запас h1" in m for m in CHK.numbers(t, H.SRC))


def test_mutant_hand_typed_p_value_is_caught():
    t = H.text().replace("0,1280", "0,0280")
    assert any("p_nw" in m for m in CHK.numbers(t, H.SRC))


def test_mutant_hand_typed_attempts_count_is_caught():
    t = H.text().replace("Выбор среди 1876 открытых пар", "Выбор среди 1500 открытых пар")
    assert any("число пар" in m for m in CHK.numbers(t, H.SRC))


def test_changed_source_changes_text_and_old_text_fails_new_source(tmp_path):
    src = H.copy_src(tmp_path)
    H.edit(src.path("vybor"), "0,377919;0,378051", "0,371234;0,378051")
    new = RUN.build(src)[H.MD]
    assert re.search(r"h1 full +0,390 +0,371234", new) and re.search(r"h1 +T2v +0,371234", new)
    assert new.count("0,377919") < H.text().count("0,377919")  # то же число в PERIOD2.csv (другой источник, не менялся) остаётся
    assert CHK.numbers(new, src) == []
    assert CHK.numbers(H.text(), src), "старый текст не должен проходить сверку с изменённым источником"


def test_changed_period_source_changes_the_period_table(tmp_path):
    src = H.copy_src(tmp_path)
    H.edit(src.path("period"), "0.379806", "0.388888")
    new = RUN.build(src)[H.MD]
    assert "0,388888" in new and "0,379806" not in new
    assert CHK.numbers(new, src) == []


def test_changed_goal_changes_margin_in_text(tmp_path):
    src = H.copy_src(tmp_path)
    H.edit(src.path("celi"), "test2019,1,0.270,", "test2019,1,0.280,")
    new = RUN.build(src)[H.MD]
    assert "Запас по тесту 2019 на h1 — 3,73 %" in new and "0,17 %" not in new
    assert CHK.numbers(new, src) == []


def test_numbers_of_the_text_are_not_literals_in_the_code():
    """В коде сборщика нет числа результата (шесть знаков после запятой) и числа открытых пар."""
    for n in ("st40_text", "st40_res", "st40_cav", "st40_run", "st40_tabl", "st40_src"):
        code = (ROOT / "models_v2/gl3v/xgbtik" / f"{n}.py").read_text(encoding="utf-8")
        assert not re.search(r"\b0[.,]\d{6}\b", code), n
        assert "1876" not in code, n
