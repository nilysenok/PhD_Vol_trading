"""HARJ-CENTR, сводка под решение владельца 06.12.2026 (блок 11): в `CENTR/ITOG_CENTR.md` и `CENTR/PERIOD_B.md` «баз.» — K14.L6250.J5-6-8-10-12.W62.U125 (числа `ITOG2/`), «K11» — прежняя базовая K11.Jl15 (числа `SRAVN_K11/`), «2-я» — вторая клетка; слова «кандидат» в этих файлах нет;
D второй клетки — 1,428 (1,428493 %), не 1,429: число теста берётся из ряда без округления до шести знаков. Мутант: число из `STUPENI.csv` (округлено) — D = 1,428509 → ловится."""
from __future__ import annotations

import re

import pytest

from models_v2.gl3v.harj_centr import ct_spec as S, k7_itog as IT, k7_period_md as PMD, k7_versii as VS
from models_v2.gl3v.harj_pril import pr_src as R
from tests.test_gl3v_harj_centr_kit import killed_assert, load_mutant

VSM = "models_v2.gl3v.harj_centr.k7_versii"


def versions():
    return dict(VS.versions())


def test_roles_base_is_k14_prev_is_k11_second_is_k15():
    vs = versions()
    assert [a for a, _ in VS.versions()] == ["баз.", "K11", "2-я"]
    assert vs["баз."]["id"] == "K14.L6250.J5-6-8-10-12.W62.U125" and vs["K11"]["id"] == "K11.Jl15" and vs["2-я"]["id"] == VS.SECOND


def test_numbers_come_from_the_right_packages():
    vs, a, b = versions(), R.csv("ITOG2/PERIOD_CHISLA.csv"), R.csv("SRAVN_K11/PERIOD_CHISLA.csv")
    for h in R.H:
        assert vs["баз."]["A"][h] == pytest.approx(a[(a["число"] == "full") & (a["h"] == h)]["до_2025"].iloc[0], abs=1e-12)
        assert vs["K11"]["A"][h] == pytest.approx(b[(b["число"] == "full") & (b["h"] == h)]["до_2025"].iloc[0], abs=1e-12)
    assert vs["баз."]["A"][1] != vs["K11"]["A"][1]


def test_second_cell_d_is_1428_not_1429():
    v = versions()["2-я"]
    assert VS.dist(v, "A") == pytest.approx(1.428493, abs=1e-6) and VS.dist(v, "A") < 1.4285


def test_summary_files_roles_and_no_candidate_word():
    for f in ("ITOG_CENTR.md", "PERIOD_B.md"):
        t = (S.DOCS / f).read_text(encoding="utf-8")
        assert "кандидат" not in t.lower() and "1.429" not in t and "1,429" not in t, f
        assert re.search(r"баз\. — K14\.L6250\.J5-6-8-10-12\.W62\.U125 \(базовая (HAR-J )?с 06\.12\.2026", t) and "K11 — K11.Jl15 (прежняя базовая, строка сравнения" in t, f
    assert (S.DOCS / "ITOG_CENTR.md").read_text(encoding="utf-8") == IT.itog_md() and (S.DOCS / "PERIOD_B.md").read_text(encoding="utf-8") == PMD.period_b_md()


def test_circle_texts_keep_candidate_wording():
    """Тексты кругов — история отбора: K14 там «кандидат по правилу» (не менялись)."""
    t = (S.docs(15) / "VYBOR.md").read_text(encoding="utf-8")
    assert "кандидат по правилу" in t


def check_second_cell_d(m) -> None:
    assert m.dist(m.cell(m.SECOND), "A") < 1.4285


def test_mutant_rounded_test_number_is_caught():
    check_second_cell_d(VS)
    m = load_mutant(VSM, '"T": {h: M.m17_test(test[h]) for h in H}', '"T": {h: float(r[f"test2019_h{h}"]) for h in H}', "round")
    assert killed_assert(check_second_cell_d, m)


def test_mutant_new_base_read_from_k11_package_is_caught():
    def check(m):
        assert m.base()["A"][1] == pytest.approx(0.48245905604355954, abs=1e-12)
    check(VS)
    m = load_mutant(VSM, "return _pack(ITOG2, NEW_BASE, 14)", "return _pack(SRAVN_K11, NEW_BASE, 14)", "pack")
    assert killed_assert(check, m)


def check_base_name(vs, base_id: str) -> None:
    """Правило кругов 12–14, константа версии, id первой версии сводки и база приложения называют одну клетку."""
    assert vs.rule_candidate() == vs.NEW_BASE == base_id == dict(vs.versions())["баз."]["id"]


def test_rule_still_names_k14_base_name_agrees_with_appendix():
    check_base_name(VS, R.BASE)
