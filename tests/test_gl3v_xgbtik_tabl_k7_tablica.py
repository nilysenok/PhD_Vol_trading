"""tabl круга 7: таблица гиперпараметров по горизонтам из ячеек трёх разных версий (синтетика с известным ответом): h1 — общий выбор по сетке, h5 — деревья общие для бумаг
(одна модель на якорь, точка сетки в `setka_point`), h22 — усадка (значения из ячеек источника, мета усадки сверяется с источником).

Мутанты (копия пакета): точка сетки читается из `point` (у ступени с одной точкой — не из файла сетки); мета усадки не сверяется с источником; число моделей группы = бумаги × якоря;
статистики горизонтов берутся все с первого; расхождение общей части состава не замечается.
"""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_helpers as HH
import test_gl3v_xgbtik_tabl_helpers as H
import test_gl3v_xgbtik_tabl_k7_helpers as K
from test_gl3v_xgbtik_tabl_k7_helpers import k7world  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import tabl_k7

MD, CSV = "TABL_GIPERPARAMETRY_TIK.md", "TABL_GIPERPARAMETRY_TIK.csv"


def row(text, param, h):
    return H.pick(text, param, f"h{h}")


def test_values_by_horizon_from_each_versions_cells(k7world):
    f = K.build(k7world)
    for h, want in ((1, ("3", "8", "4", "4", "9")), (5, ("3", "3", "3", "9", "9")), (22, ("4", "8", "4", "4", "9"))):
        r = row(f[CSV], "max_depth", h)
        assert (r["значения: мин"], r["значения: макс"], r["самое частое значение"], r["с ним единиц"], r["всего единиц"]) == want, h
    assert row(f[CSV], "n_estimators", 1)["значения: макс"] == "2000" and row(f[CSV], "n_estimators", 5)["значения: макс"] == "500"


def test_group_has_one_model_per_anchor_and_shrink_has_w(k7world):
    f = K.build(k7world)
    n = {h: row(f[CSV], "число деревьев на модель (среднее)", h)["всего единиц"] for h in (1, 5, 22)}
    assert n == {1: "153", 5: "9", 22: "153"}
    w = [r for r in H.rows_of(f[CSV]) if r["параметр"] == "доля поправки деревьев w"]
    assert [(r["h"], r["самое частое значение"]) for r in w] == [("h22", "0.25")]
    assert "9 итоговых (по одной на якорь)" in f[MD]


def test_single_point_stage_is_matched_to_grid_by_setka_point(k7world):
    md = K.build(k7world)[MD]
    assert "точка 1 файла `setka.csv`" in md and "сетка не определена" not in md
    assert "точка сетки не выбирается, она задана заранее (точка 1 файла `setka.csv`)" in md


def test_versions_and_sources_are_named(k7world):
    md = K.build(k7world)[MD]
    assert "| h5 | `T12_20v100` | `T2c30` |" in md and "| h22 | `T19u25` | `T2a` |" in md and "картина А в" in md
    assert "h22: форма `T2a`: exp(ŷ + 0.5·s²)" in md and "(ŷ — уже усаженный прогноз)" in md and "h1: форма `T2c30`: exp(ŷ + 0.3·s²)" in md


def test_value_outside_range_in_one_pair_is_named(k7world):
    def edit(m):
        if (m["h"], m["year"]) == (22, 2020):
            m["params"] = {**m["params"], "max_depth": 9}
    H.write_cells(k7world["root"], K.SRC, edit=lambda m: (K.gp_edit(m), edit(m)))
    K.write_u(k7world["root"])
    f = K.build(k7world)
    assert "**Все значения внутри диапазонов таблицы 2.6: нет** (26 из 27" in f[MD] and "вне: h22 2020" in f[MD]
    assert row(f[CSV], "max_depth", 22)["все внутри диапазона"] == "нет" and row(f[CSV], "max_depth", 1)["все внутри диапазона"] == "да"
    line = next(x for x in f[MD].splitlines() if x.startswith("| h22 | да"))
    assert line.split("|")[5:6] == [" нет "]  # 2020 — четвёртый год (2017…): столбцы после метки h


def test_all_inside_gives_27_of_27_and_matrix(k7world):
    md = K.build(k7world)[MD]
    assert "**Все значения внутри диапазонов таблицы 2.6: да** (27 из 27 пар (h, якорь)" in md
    assert "| h1 | да | да | да | да | да | да | да | да | да |" in md


def test_shrink_meta_must_equal_source(k7world):
    for field, bad in (("n_estimators", 750), ("source_key", "чужой"), ("w", 0.5), ("source", "T12_15"), ("point", 3)):
        K.write_u(k7world["root"], edit=lambda m, f=field, b=bad: m.update({f: b}))
        with pytest.raises(ValueError, match="не совпадает с ячейкой источника"):
            K.build(k7world)
    K.write_u(k7world["root"], edit=lambda m: m.update(params={**m["params"], "max_depth": 5}))
    with pytest.raises(ValueError, match="не совпадает"):
        K.build(k7world)


def test_group_meta_must_be_consistent(k7world):
    def edit(m):
        K.v100_edit(m)
        m["n_pool_tickers"] = 3
    H.write_cells(k7world["root"], K.G, edit=edit)
    with pytest.raises(ValueError, match="разные ω, точка сетки или число бумаг пула"):
        K.build(k7world)


def test_common_composition_must_agree_between_horizons(k7world):
    def edit(m):
        K.v100_edit(m)
        m["floor_final"] = None  # у h5 нет пола — общая часть описания («пол») неверна для трёх горизонтов
    H.write_cells(k7world["root"], K.G, edit=edit)
    with pytest.raises(ValueError, match="состав модели «notes»"):
        K.build(k7world)


def test_unsupported_stage_is_refused(k7world):
    with pytest.raises(ValueError, match="описание модели для неё не написано"):
        K.build(k7world, versions={1: (K.SRC, "T2c30"), 5: ("T12_15", "T2c30"), 22: (K.U, "T2a")})


def scen_base(w, m):
    f = K.build(w, mod=m)
    assert "точка 1 файла `setka.csv`" in f[MD]
    assert {h: row(f[CSV], "число деревьев на модель (среднее)", h)["всего единиц"] for h in (1, 5, 22)} == {1: "153", 5: "9", 22: "153"}
    assert row(f[CSV], "max_depth", 5)["самое частое значение"] == "3" and row(f[CSV], "max_depth", 22)["самое частое значение"] == "4"
    assert row(f[CSV], "max_depth", 1)["значения: макс"] == "8"


def scen_shrink(w, m):
    K.write_u(w["root"], edit=lambda x: x.update(source_key="чужой"))
    K.refuses(w, m)


def scen_compose(w, m):
    H.write_cells(w["root"], K.G, edit=lambda x: (K.v100_edit(x), x.update(floor_final=None)))
    K.refuses(w, m)


MUTANTS = [("tabl_gp.py", 'p = m.get("setka_point", m["point"])', 'p = m["point"]', scen_base),  # точка из `point`: у T20v это 0, а не точка файла сетки
           ("tabl_k7.py", 'm.get("source_key") == s.get("key")', "True", scen_shrink),  # ключ источника не сверяется
           ("tabl_k7.py", 'c["fx"]["n_models"] = {h: len(anchors)}', 'c["fx"]["n_models"] = {h: c["fx"]["n_models"][h]}', scen_base),  # модели группы = бумаги × якоря
           ("tabl_k7.py", 'if cs[h]["fx"][k] != first["fx"][k]:', "if False:", scen_compose),  # расхождение общей части не замечается
           ("tabl_k7.py", '{h: cs[h]["gp"]["params"][n][h] for h in horizons}', '{h: cs[horizons[0]]["gp"]["params"][n][horizons[0]] for h in horizons}', scen_base)]  # статистики h1 везде


@pytest.mark.parametrize("fname,old,new,sc", MUTANTS)
def test_mutants_are_caught(k7world, tmp_path, fname, old, new, sc):
    sc(k7world, tabl_k7)
    w2 = {**k7world}
    K.write_u(k7world["root"])
    H.write_cells(k7world["root"], K.G, edit=K.v100_edit)
    pkg = HH.mutant(tmp_path, fname, old, new)
    assert K.killed(sc, w2, HH.mod(pkg, "tabl_k7"))
