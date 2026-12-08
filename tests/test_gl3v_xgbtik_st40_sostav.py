"""Тесты состава описания ИТ-Л4: шесть разделов в порядке задания, приложения, шесть обязательных оговорок, ширина таблиц, формы T2v и T2a по коду, имена ступеней только в скобках и в приложении,
побитная повторяемость файлов (`st40_run --check`). Файлы пишет `python3 -m models_v2.gl3v.xgbtik.st40_run --write`."""
from __future__ import annotations

import re

import test_gl3v_xgbtik_st40_helpers as H

from models_v2.gl3v.xgbtik import st40_run as RUN, st40_tabl as T

SECTIONS = ["## 1. Данные и цель", "## 2. Опора: логарифмическая HAR по панели 17 бумаг", "## 3. Деревья", "## 4. Протокол", "## 5. Результаты", "## 6. Честные оговорки", "## Приложение А.", "## Приложение Б."]


def test_six_sections_in_order_then_appendices():
    t = H.text()
    pos = [t.index("\n" + s) for s in SECTIONS]
    assert pos == sorted(pos) and len(set(pos)) == len(pos)


def test_section3_has_required_subsections():
    s3 = H.section(H.text(), "## 3. Деревья", "## 4. Протокол")
    for k in ("3.1. Устройство", "3.2. Входы и целевая функция", "3.3. Гиперпараметры", "3.4. Доля поправки и запрет", "3.5. Обратное преобразование и формы"):
        assert k in s3
    for k in ("base_margin", "reg:squarederror", "ln(RV + ε)", "таблицы 2.6", "27 из 27", "w: h1 — 1, h5 — 0,25, h22 — 0,25", "суббота или воскресенье"):
        assert k in s3, k


def test_section2_states_taken_and_not_taken_from_harj():
    s2 = H.section(H.text(), "## 2. Опора: логарифмическая HAR по панели 17 бумаг", "## 3. Деревья")
    for k in ("Что взято из HAR-J K14 и что нет", "логарифмическая связь вместо степени", "общие для бумаг наклоны вместо отдельной регрессии", "собственные регрессоры", "62 месяца", "0,625", "1,25^(1/0,625)"):
        assert k in s2, k


def test_six_mandatory_caveats_present_without_softening():
    s6 = H.section(H.text(), "## 6. Честные оговорки", "## Приложение А.")
    must = [r"Основную точность даёт опора, а не деревья", r"деревья не улучшают опору ни на одном горизонте", r"цель теста 2019 не берётся на горизонтах h1, h5",
            r"Выбор среди \d+ открытых пар", r"потолок", r"Запас по тесту 2019 на h1 — 0,17 %", r"Версия хуже K14 в отдельные годы", r"h1: 2018 .*2020", r"2022 годе",
            r"Правила круга 11 придуманы после просмотра full", r"На h22 превосходство над K14 на уровне 5 % не подтверждено"]
    for m in must:
        assert re.search(m, s6), m
    assert not re.search(r"(?i)\bвозможно\b|\bв целом\b|незначительн", s6)


def test_stage_names_only_in_brackets_and_appendix():
    t = H.text()
    app_b = t.index("\n## Приложение Б.")
    for i, ln in enumerate(t.splitlines()):
        if re.search(r"T28|T12_28|lxc62", ln):
            assert "(ступень `" in ln or t.index(ln) > app_b, f"строка {i + 1}: имя ступени вне скобок и приложения"


def test_wide_tables_are_not_wider_than_60():
    for name, text in H.built().items():
        if name.endswith(".md"):
            assert T.too_wide(text) == [], name


def test_wide_check_catches_a_wide_block():
    assert T.too_wide("```\n" + "x" * 61 + "\n```\n") and T.too_wide("| " + "x" * 61 + " |") and not T.too_wide("```\n" + "x" * 60 + "\n```\n")


def test_forms_t2v_t2a_described_by_code_formula_and_refs():
    t = H.text()
    s35 = H.section(t, "### 3.5.", "## 4. Протокол")
    assert "exp(ŷ + s²_обуч/2)" in s35 and "exp(ŷ + s²_в(i, Y)/2)" in s35 and "будущие якоря не входят" in s35
    for what, frag in (("форма T2a: ŷ + s²_обуч/2", "/ 2"), ("форма T2v: ŷ + s²_в/2", "/ 2")):
        m = re.search(r"- \[\d+\] " + re.escape(what) + r" — `([^`:]+):(\d+)`", t)
        assert m, what
        line = open(RUN.OUT.parents[4] / m.group(1), encoding="utf-8").read().splitlines()[int(m.group(2)) - 1]
        assert frag in line, (what, line)


def test_files_are_bitwise_reproducible():
    assert RUN.check(H.built()) == 0


def test_check_reports_a_changed_file(tmp_path, monkeypatch):
    out = dict(H.built())
    out[H.MD] = out[H.MD].replace("0,269554", "0,269555", 1)
    assert RUN.check(out) == 1
