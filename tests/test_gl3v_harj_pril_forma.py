"""HARJ-PRIL, форма приложения к главе 3: у каждой таблицы подпись «Таблица П.<буква>.<n>» и ровно одна фраза вывода; ширина таблиц ≤ 60; файлы на диске равны пересборке; README перечисляет восемь файлов.
Мутанты: вывод из двух фраз; таблица без подписи; строка шире 60; два вывода под таблицей; подпись с чужой буквой; пропущенный вывод — проверка формы обязана упасть."""
from __future__ import annotations

import pytest

from models_v2.gl3v.harj_pril import pr_build as B, pr_fmt as F, pr_forma as FM, pr_src as R
from tests.test_gl3v_harj_centr_kit import load_mutant

OK = "# T\n\n**Таблица П.а.1. подпись**\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nВывод: одна фраза.\n"


def test_eight_files_and_readme_exist_and_listed():
    text = (R.PRIL / "README.md").read_text(encoding="utf-8")
    for _, m, _ in B.MODULES:
        assert (R.PRIL / m.FILE).exists() and m.FILE in text, m.FILE
    assert len(B.MODULES) == 8 and [x[0] for x in B.MODULES] == list("абвгдежз")


def test_all_files_form_ok_on_disk():
    assert B.forma() == []
    ok, lines = B.cmd_forma()
    assert ok and "ширина > 60: 0" in lines[0]


def test_disk_equals_rebuild():
    ok, lines = B.cmd_check()
    assert ok, lines


def test_known_good_text_passes():
    assert FM.check_text(OK, "а") == []


@pytest.mark.parametrize("bad, why", [
    (OK.replace("Вывод: одна фраза.", "Вывод: одна фраза. Вторая фраза."), "вывод"),
    (OK.replace("**Таблица П.а.1. подпись**\n\n", ""), "таблиц"),
    (OK.replace("| 1 | 2 |", "| " + "x" * 70 + " | 2 |"), "шире"),
    (OK + "\nВывод: ещё один.\n", "вывод"),
    (OK.replace("П.а.1", "П.б.1"), "ожидалась"),
    (OK.replace("\nВывод: одна фраза.\n", "\n"), "вывод"),
])
def test_mutants_in_form_are_caught(bad, why):
    res = FM.check_text(bad, "а")
    assert res and any(why in x for x in res), res


def test_doc_refuses_two_sentences_and_wide_table():
    d = F.Doc("а", "T", [])
    with pytest.raises(ValueError):
        d.table("c", ["a"], [["1"]], "Первая. Вторая.")
    with pytest.raises(ValueError):
        d.table("c", ["a"], [["x" * 70]], "Одна.")


def test_one_phrase_edges():
    assert F.one_phrase("К14.W62 лучше K11.Jl15 на 0,5 %.") and not F.one_phrase("Две. Фразы.") and not F.one_phrase("без точки") and not F.one_phrase("")


def test_pct_zero_has_no_sign_and_minus_is_unicode():
    assert F.pct(-0.001, 2) == "0,00" and F.pct(-1.41, 2) == "−1,41" and F.pct(1.4, 1) == "+1,4" and F.val("−1,41") == -1.41


def test_dnum_edge_keeps_five_digits():
    assert F.dnum(1.99996) == "1,99996" and F.dnum(1.428493) == "1,428" and F.dnum(1.5) == "1,500"


def test_mutant_without_width_check_is_caught():
    m = load_mutant("models_v2.gl3v.harj_pril.pr_fmt", "if len(x) > WIDTH]", "if len(x) > 10 ** 6]", "width")
    wide = [["x" * 70]]
    with pytest.raises(ValueError):
        F.md_table(["a"], wide)
    assert m.md_table(["a"], wide)  # мутант пропускает широкую таблицу; настоящая проверка формы ловит её в тексте (см. выше)
    assert FM.check_text(OK.replace("| 1 | 2 |", "| " + "x" * 70 + " | 2 |"), "а")
