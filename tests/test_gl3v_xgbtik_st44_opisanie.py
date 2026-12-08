"""Тесты листа ЗК-Л3, описание 2.2 (`st40_*`) после блока X-032: опора названа «логарифмическая HAR по панели 17 бумаг» и нигде не названа K14; факт решения владельца вместо «решений исполнителя»;
оговорки на месте; запрет по выходным описан точными датами (независимый счёт по рядам `ryady_x026`); таблица «K14, опора без деревьев, версия» и три строки сравнения — числа = csv (мутанты пойманы)."""
from __future__ import annotations

import csv
import re

import pandas as pd
import test_gl3v_xgbtik_st40_helpers as H

from models_v2.gl3v.xgbtik import st44_check as CK
from models_v2.gl3v.xgbtik.consts import DIR, DOC
from models_v2.gl3v.xgbtik.st44_src import Doc

NAME = "логарифмическая HAR по панели 17 бумаг"
CAVEATS = ("Основную точность даёт опора, а не деревья", "Выбор среди", "Тонкие запасы по целям", "Версия хуже K14 в отдельные годы", "Правила круга 11 придуманы после просмотра full",
           "Превосходство над K14 на уровне 5 % подтверждено не везде", "Отступления опоры от HAR-J K14", "Гиперпараметры не настраивались по якорям", "По бумагам",
           "Запрет поправки на выходных задел и рабочие субботы", "Что не проверено")
# «K14» называет опору: «опора — K14», «опора K14», «K14-опора», «(K14)» после слов об опоре, название опоры рядом с K14
NAMES_OPORA = [r"опор[а-я]*\s*(?:—|-|=|:|это|есть|называется)\s*(?:это\s+)?(?:сама\s+)?(?:HAR-J\s+)?K14\b", r"опор[а-я]*\s+(?:HAR-J\s+)?K14\b", r"K14[- ]опор", r"опор[а-я]*[^.\n]{0,25}\(K14\)",
               NAME + r"\s*(?:\(K14\)|—\s*(?:HAR-J\s+)?K14|=\s*K14)", r"K14\s*(?:—|-|=|:)\s*" + NAME]


def k14_names_opora(t: str) -> list:
    return [m.group(0) for p in NAMES_OPORA for m in re.finditer(p, t, re.I)]


def test_opora_is_named_in_heading_summary_and_results():
    t = H.text()
    assert f"## 2. Опора: {NAME}" in t and f"- 2. Опора: {NAME}" in t
    assert f"опора, {NAME} (линейная регрессия" in H.section(t, "**В двух словах.**", "**Оглавление.**")
    assert t.count(NAME) >= 6 and NAME in H.section(t, "### 5.4.", "### 5.5.") and NAME in H.section(t, "### 5.7.", "### 5.8.")


def test_k14_never_names_the_opora_description_and_known_phrases():
    t = H.text()
    assert k14_names_opora(t) == []
    assert "HAR-J K14 в этом тексте — только базовая версия" in t and "Что взято из HAR-J K14 и что нет" in t
    assert "«K14, опора без деревьев, версия»" in t


def test_mutant_opora_called_k14_is_caught():
    t = H.text()
    for bad in ("опора — HAR-J K14", "опора K14", "K14-опора", f"опора без деревьев (K14)", f"{NAME} (K14)", f"K14: {NAME}"):
        assert k14_names_opora(t + "\n" + bad), bad
    assert k14_names_opora(t.replace(f"## 2. Опора: {NAME}", "## 2. Опора: K14", 1))


def test_owner_decision_replaces_executor_defaults():
    t = H.text()
    assert "решения исполнителя по умолчанию" not in t and "вынесенные ему" not in t and "без решения владельца" not in t
    s6 = H.section(t, "## 6. Честные оговорки", "## Приложение А.")
    dep = next(p for p in s6.split("\n\n") if p.startswith("- **Отступления опоры"))
    for k in ("08.12.2026", "X-032", "У12, У14 и У1 — решение владельца", "правила У13 владелец оставил как есть"):
        assert k in dep, k
    assert "(блок X-032): «Версию круга 11 принимаю базовой" in H.section(t, "**Что взято из HAR-J K14", "## 3. Деревья")
    assert "оставил как есть и версию не менял" in H.section(t, "### 3.4.", "### 3.5.")


def test_all_eleven_caveats_kept():
    s6 = H.section(H.text(), "## 6. Честные оговорки", "## Приложение А.")
    bullets = [p for p in s6.split("\n\n") if p.startswith("- **")]
    assert len(bullets) == 11
    for c in CAVEATS:
        assert any(b.startswith("- **" + c) for b in bullets), c


def weekend_dates():
    d = pd.read_parquet(DIR / "ryady_x026" / "XGB_X026_h1.parquet", columns=["date"])
    w = pd.to_datetime(d["date"])
    wk = w[w.dt.weekday >= 5]
    return wk.value_counts().sort_index(), int((w.dt.year == 2025).sum())


def test_weekend_dates_exactly_as_independent_count_from_series():
    t, (cnt, n25) = H.text(), weekend_dates()
    s34 = H.section(t, "### 3.4.", "### 3.5.")
    assert len(cnt) == 72 and int(cnt.sum()) == 1201 and n25 == 5383
    assert "дат — 72, строк — 1201" in s34 and "дат — 65" in s34 and "строк — 1082" in s34 and "20,1 %" in s34 and "суббот — 33, воскресений — 32" in s34
    wk = [d for d in cnt.index if d.year < 2025]
    assert len(wk) == 7
    for d in wk:
        assert d.strftime("%d.%m.%Y") in s34, d
    assert "с 01.03.2025 по 28.12.2025" in s34 and "01.11.2025" in s34 and "внешний факт не вносился" in s34
    for y, dts, strok in ((2018, 3, 51), (2021, 1, 17), (2024, 3, 51), (2025, 65, 1082)):
        assert re.search(rf"{y}\s+\d+\s+{dts}\s+{strok}\s", s34), y
    assert "все три горизонта" in s34 or "на всех трёх горизонтах" in s34
    s6 = H.section(t, "## 6. Честные оговорки", "## Приложение А.")
    assert "01.11.2025" in s6 and "2018 — 51 из 4318" in s6 and "2025 — 1082 из 5383" in s6


def test_weekend_csv_matches_cell_meta_or_build_fails(tmp_path):
    """Мутант: число строк года в VYHODNYE.csv расходится с метой ячеек версии — сборка отказывает (ValueError)."""
    import pytest

    src = H.copy_src(tmp_path)
    H.edit(src.path("vyhod"), "god;2018;;;;3;51;4318", "god;2018;;;;3;52;4318")
    with pytest.raises(ValueError, match="расходится с метой"):
        H.RUN.build(src)


def vklad():
    rows = [r for r in csv.DictReader((ln for ln in open(DOC / "itog_x026/VKLAD.csv", encoding="utf-8") if not ln.startswith("#")), delimiter=";") if r["tip"] == "uroven"]
    return {(r["h"], r["ryad"], r["okno"]): float(r["m17"]) for r in rows}


def test_tri_table_numbers_equal_csv_and_vklad():
    t, doc = H.text(), Doc()
    s = H.section(t, "### 5.7.", "## 6. Честные оговорки")  # только подразделы 5.7 и 5.8: в 5.4 стоят похожие строки и скрыли бы расхождение
    assert CK.numbers_tri(s, doc) == []
    assert len(CK.numbers_tri("", doc)) > 60
    tri = [r for r in CK.raw(doc.path("tri")) if r["tip"] == "uroven" and r["okno"] in ("full", "bez2022", "2019", "dev")]
    v = vklad()
    for r in tri:
        if r["ryad"] in ("K14", "опора", "версия"):
            assert abs(float(r["m17"]) - v[(r["h"], r["ryad"], r["okno"])]) < 5e-7, r


def test_tri_and_stroki_are_in_results_section():
    t = H.text()
    s57, s58 = H.section(t, "### 5.7.", "### 5.8."), H.section(t, "### 5.8.", "## 6. Честные оговорки")
    assert "«K14, опора без деревьев, версия»" in s57 and s57.count("K14>опора") == 12 and s57.count("опора>версия") == 12
    for k in ("(а) опора только из частей K14", "(б) опора по каждой бумаге отдельно", "(в) прежняя версия X-025 на честно посчитанной опоре"):
        assert k in s58, k
    taken = {}
    for r in CK.raw(Doc().path("stroki")):
        taken.setdefault((r["blok"], r["stroka"]), 0)
        taken[(r["blok"], r["stroka"])] += int(r["celi_vzyato"])
    assert taken[("a", "выбор")] == 5 and taken[("b", "выбор")] == 7
    for n in set(taken.values()):
        assert f"взято {n} из 8" in s58
    assert "новых пар не открыто" in s58


def test_mutant_hand_typed_number_in_tri_or_stroki_is_caught():
    s, doc = H.section(H.text(), "### 5.7.", "## 6. Честные оговорки"), Doc()
    for old, new in (("K14     0,4825", "K14     0,4826"), ("K14>опора     full А     -21,9", "K14>опора     full А     -21,8"), ("0,3926  0,3927", "0,3926  0,3928")):
        assert old in s, old
        assert CK.numbers_tri(s.replace(old, new, 1), doc), old
