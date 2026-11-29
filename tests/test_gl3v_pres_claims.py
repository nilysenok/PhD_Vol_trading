"""Р4-PRES: решения владельца в формулировках — H1 не подтверждена (66), гибрид h5/h22 = «резерв», не достижение (47)."""
from __future__ import annotations

from pathlib import Path

import pytest

from models_v2.gl3v.pres import build, claims, s_oth, s_res, s_text, slide
from models_v2.gl3v.pres.src import FINAL, BuildError, Src


@pytest.fixture(scope="module")
def rendered():
    return build.render_all(Src())


def test_real_slides_pass_rules(rendered):
    for name, text in rendered.items():
        assert claims.check_text(text) == [], name


def test_mutant_reserve_removed_is_caught(rendered):
    t = rendered["SLAJD_13.md"].replace("гибрид не построен, резерв = ", "гибрид построен, ")
    assert any("резерв" in p for p in claims.check_text(t))


def test_mutant_reserve_label_dropped_in_table_row_is_caught(rendered):
    """(109): в строке таблицы h5 — канал C7 ANC (подпись канала из манифеста), резерв HAR-C — справочно; h22 — «резерв = …». Мутант: слово «резерв» снято со строки целиком."""
    import json
    t = rendered["SLAJD_25.md"]
    anc = json.loads((Path(__file__).resolve().parents[1] / "docs/otchety/gl3v/FIX/FIX_h5.json").read_text(encoding="utf-8"))["hybrid"]["id"].split(".")[-1]
    assert f"h5: C7 {anc}" in t and "h22: резерв" in t and "h5: резерв" not in t  # прежняя подпись «h5: резерв = HAR-C» — канал указывал на резерв
    assert claims.check_text(t) == []
    assert claims.check_text(t.replace("резерв", "модель"))  # без слова «резерв» строка с гибридом h5 и h22 нарушает (47)
    assert claims.check_text(t.replace(f"h5: C7 {anc}", "h5: гибрид").replace("резерв", "модель"))


@pytest.mark.parametrize("name", ["SLAJD_4.md", "SLAJD_7.md", "SLAJD_13.md", "SLAJD_16.md"])
def test_mutant_h1_confirmed_is_caught(rendered, name):
    t = rendered[name]
    assert "H1" in t
    # мутант: все формы отрицания сняты («не подтверждена», «не подтверждён» у h5 C7 ANC на full), иначе строка с другим «не подтверждён» маскирует снятое
    mut = t.replace("не подтверждена", "подтверждена").replace("не подтверждён", "подтверждён").replace("недостаточно данных", "подтверждена")
    assert any("H1" in p for p in claims.check_text(mut))


def test_mutant_hybrid_h22_reached_goal_is_caught(rendered):
    t = rendered["SLAJD_16.md"] + "\n- Гибрид h22 достиг цели 0,700, резерв = HAR-J FINAL.\n"
    assert any("достижение" in p for p in claims.check_text(t))
    assert claims.check_text(rendered["SLAJD_16.md"] + "\n- Гибрид h22 не достиг цели, резерв = HAR-J FINAL.\n") == []


def test_mutant_project_declared_complete_is_caught(rendered):
    assert claims.check_text(rendered["SLAJD_16.md"] + "\n- Проект завершён.\n")


def test_mutant_h2_confirmed_is_caught(rendered):
    assert claims.check_text(rendered["SLAJD_16.md"] + "\n- H3 подтверждена.\n")


def test_source_without_reserve_makes_build_refuse():
    live = Src().text(FINAL)
    assert "резерв = " in live
    with pytest.raises(BuildError, match="резерв"):
        build.render_all(Src(overlay={FINAL: live.replace("резерв = ", "модель = ")}))


def test_generator_that_drops_reserve_from_verdicts_is_refused(monkeypatch):
    def no_reserve(src, row, h):
        return row["Вывод"].split(":")[0]

    for mod in (slide, s_text, s_res, s_oth):
        monkeypatch.setattr(mod, "vshort", no_reserve)
    with pytest.raises(BuildError, match="резерв"):
        build.render_all(Src())


def test_reserve_labels_are_in_slides_with_hybrid_numbers(rendered):
    for name in ("SLAJD_7.md", "SLAJD_13.md", "SLAJD_25.md"):
        assert "резерв = " in rendered[name], name
