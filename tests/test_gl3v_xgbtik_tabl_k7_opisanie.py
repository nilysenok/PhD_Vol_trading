"""tabl круга 7: описание модели для раздела 2.2.3 — на синтетическом мире с известным ответом. Общая часть и отличия по горизонтам; числа — из меты ячеек (гиперпараметры по якорям,
число моделей); фраза о вечерней сессии; прямые строки о справке без деревьев (слова «лучше»/«хуже» строятся сравнением чисел файлов, а не вписаны); gamma «как есть»;
в основном тексте нет названий ступеней вне скобок.

Мутанты (копия пакета): знак сравнения со справкой перепутан; строка о справке строится и для h1; годы якорей сведены без учёта значений гиперпараметров.
"""
from __future__ import annotations

import re

import pytest
import test_gl3v_xgbtik_helpers as HH
import test_gl3v_xgbtik_tabl_k7_helpers as K
from test_gl3v_xgbtik_tabl_k7_helpers import k7world  # noqa: F401  (фикстура)

OPIS = "OPIS.md"
VECHER = "RV и объём дня t с 22.06.2020 включают вечернюю сессию"


def text(w, **kw):
    return K.build(w, **kw)[OPIS]


def test_structure_evening_phrase_and_gamma(k7world):
    t = text(k7world)
    for head in ("## 1. Общая часть", "## 2. Отличия по горизонтам", "### h1", "### h5", "### h22", "## 3. Прямо о том, что деревья дают", "## 4. Диапазоны таблицы 2.6",
                 "## 5. Оговорки: чего по коду установить нельзя", "## Приложение А. Ссылки на код: файл:строка", "## Приложение Б. Версии по горизонтам"):
        assert t.count(head + "\n") == 1, head
    assert f"**Срез времени признаков.** {VECHER} [" in t
    assert "gamma = 0.0, max_bin = 256, tree_method = hist, зерно 42" in t and "отдельной настройки под эти горизонты нет" in t


def test_per_horizon_differences_use_cell_numbers(k7world):
    t = text(k7world)
    assert "exp(ŷ + 0,30·s²) (форма `T2c30`)" in t.split("### h5")[0] and "exp(ŷ + 0,50·s²) (форма `T2a`)" in t.split("### h22")[1]
    assert "ŷ = опора + 0,25 × (ŷ деревьев − опора)" in t and "Доля 0,25 задана ступенью, внутри не подбирается" in t
    assert "Деревья общие для 17 бумаг: одна модель на якорь" in t and "Итоговых моделей деревьев — 9 (по одной на якорь), а не 153" in t
    assert "Деревья своей бумаги: 17 моделей на якорь" in t and "точка 1 файла сетки" not in t and "номер 1 файла сетки" in t


def test_hyperparameters_by_anchor_known_answer(k7world):
    t = text(k7world)
    h1, h5, h22 = (t.split("### h1")[1].split("### h5")[0], t.split("### h5")[1].split("### h22")[0], t.split("### h22")[1].split("## 3.")[0])
    for want in ("якоря 2017–2018: точка сетки 1; max_depth 3", "якорь 2019: точка сетки 1;", "n_estimators 750", "якоря 2021–2023: точка сетки 0; max_depth 4", "якорь 2024: точка сетки 2;", "якорь 2025: точка сетки 3;"):
        assert want in h1, want
    assert "якоря 2017–2025: точка сетки 1; max_depth 3, learning_rate 0.01" in h5
    assert "якоря 2017–2020: точка сетки 2; max_depth 6" in h22 and "якоря 2021–2024: точка сетки 0; max_depth 4" in h22 and "якорь 2025: точка сетки 3; max_depth 8" in h22


def test_direct_lines_compare_numbers_from_files(k7world):
    t = text(k7world).split("## 3.")[1].split("## 4.")[0]
    h22 = next(x for x in t.splitlines() if x.startswith("- Прямо: на h22"))
    assert "доля деревьев в прогнозе — 0,25; справка без деревьев" in h22 and "на dev лучше версии (0,5020 против 0,5109), на full лучше версии (0,7557 против 0,7795)" in h22
    h5 = next(x for x in t.splitlines() if x.startswith("- Прямо: на h5"))
    assert "на dev лучше версии (0,3746 против 0,3799), на full хуже версии (0,6736 против 0,6726)" in h5


def test_direct_lines_flip_when_the_numbers_flip(k7world):
    K.write_choice(k7world["tmp"], spravka=[("T18gp_0", "T2c30", 5, "0,3746", "0,6736", "0,3820"), ("T18gp_0", "T2a", 22, "0,6000", "0,7795", "0,4512")])
    h22 = next(x for x in text(k7world).splitlines() if x.startswith("- Прямо: на h22"))
    assert "на dev хуже версии (0,6000 против 0,5109), на full не отличается версии" in h22


def test_missing_reference_row_is_refused(k7world):
    K.write_choice(k7world["tmp"], spravka=[("T18gp_0", "T2c30", 5, "0,3746", "0,6736", "0,3820")])
    with pytest.raises(ValueError, match="нужна одна"):
        text(k7world)


def strip_parentheses(s: str) -> str:
    while True:
        t = re.sub(r"\([^()]*\)", "", s)
        if t == s:
            return t
        s = t


def test_no_stage_names_in_main_text_outside_parentheses(k7world):
    t = text(k7world)
    main = t.split("## Приложение А")[0]
    assert re.findall(r"\bT\d\w*", strip_parentheses(main)) == []
    assert "`T12_20v100`" in t.split("## Приложение Б")[1] and "(ступень `T19u25`, форма прогноза `T2a`)" in main  # первое упоминание — в скобках


def test_every_reference_marker_has_an_appendix_row(k7world):
    t = text(k7world)
    body, app = t.split("## Приложение А")[0], t.split("## Приложение А")[1].split("## Приложение Б")[0]
    used = sorted({int(x) for x in re.findall(r"\[(\d+)\]", body)})
    rows = [int(x) for x in re.findall(r"^\| (\d+) \|", app, re.M)]
    assert used == rows == list(range(1, len(rows) + 1))


def test_caveats_name_what_code_cannot_establish(k7world):
    c = text(k7world).split("## 5.")[1].split("## Приложение А")[0]
    for s in ("Число листьев деревьев не сохраняется", "код этого правила не содержит", "а не по самим деревьям", "`setka_point`", "Фраза о вечерней сессии — слова блока владельца", "Смысл поправки c·s² в коде не объяснён"):
        assert s in c, s


def scen_words(w, m):
    h22 = next(x for x in K.build(w, mod=m)[OPIS].splitlines() if x.startswith("- Прямо: на h22"))
    assert "на dev лучше версии (0,5020 против 0,5109), на full лучше версии (0,7557 против 0,7795)" in h22


def scen_h1_skipped(w, m):
    assert "- Прямо: на h1" not in K.build(w, mod=m)[OPIS]


def scen_groups(w, m):
    t = K.build(w, mod=m)[OPIS]
    assert "якоря 2017–2018: точка сетки 1;" in t and "якорь 2019: точка сетки 1;" in t


MUTANTS = [("tabl_opis.py", 'return "лучше" if b < a else', 'return "лучше" if b > a else', scen_words),  # знак сравнения
           ("tabl_opis.py", "        if h == H1:\n            continue\n", "", scen_h1_skipped),  # строка о справке и для h1: у h1 нет строки в файле круга 7 -> отказ
           ("tabl_opis.py", "tuple(tabl_gp.value(mt, n) for n in PARAMS)", "()", scen_groups)]  # значения гиперпараметров не различают якоря


@pytest.mark.parametrize("fname,old,new,sc", MUTANTS)
def test_mutants_are_caught(k7world, tmp_path, fname, old, new, sc):
    sc(k7world, None)  # на настоящем пакете проходит
    pkg = HH.mutant(tmp_path, fname, old, new)
    assert K.killed(sc, k7world, HH.mod(pkg, "tabl_k7"))
