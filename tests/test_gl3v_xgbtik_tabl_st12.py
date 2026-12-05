"""tabl: генератор описывает ступени круга 5 (st12: T12_17o / T12_17p / T12_17l), а не только Т15 — опора читается из реестра `st12_stages.BASE`, не зашита.

Известный ответ (синтетика `test_gl3v_xgbtik_tabl_helpers`): коэффициент i-го регрессора бумаги = база_i + 0,01·k + 0,001·(год − первый якорь), среднее по 17 бумагам =
база_i + 0,08 + сдвиг года; у каждого регрессора своя база, поэтому перепутанные столбцы (sn0 ↔ v0) дают другие числа.
Мутанты (копии пакета): метка v0 подменена меткой sn0; в реестре опоры перепутан порядок; пол не упомянут; вариант меты не сверяется с реестром.
"""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_helpers as HH
import test_gl3v_xgbtik_tabl_helpers as H
from test_gl3v_xgbtik_tabl_helpers import world  # noqa: F401  (фикстура)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, tabl_run

BASES = {"o": (-2.0, 0.3, 0.2, 0.1, 0.05, 0.7), "p": (-2.0, 0.3, 0.2, 0.1, 0.05), "l": (-2.0, 0.3, 0.2, 0.1, 0.05, 0.4, 0.6)}
LABELS = {"o": ["const", "ln d0", "ln w0", "ln m0", "sn0", "v0"], "p": ["const", "ln d0", "ln w0", "ln m0", "sn0"],
          "l": ["const", "ln d0", "ln w0", "ln m0", "sn0", "ln d1", "ln d2"]}
SHIFT = 0.001 * (2025 - consts.ANCHORS[0])


def edit_of(var: str, floor=None):
    base = BASES[var]

    def edit(m: dict) -> None:
        d = 0.01 * data.TICKERS.index(m["ticker"]) + 0.001 * (m["year"] - consts.ANCHORS[0])
        m.update(var=var, har_final=[b + d for b in base], floor_final=floor)
    return edit


def files(world, tmp_path, var, floor=None, **over):  # noqa: F811
    stage = {"o": "T12_17o", "p": "T12_17p", "l": "T12_17l"}[var]
    H.write_cells(tmp_path / "c", stage=stage, edit=edit_of(var, floor))
    f = H.build(world, root=tmp_path / "c", stage=stage, **over)
    sfx = f"__{stage}_T2p"
    return f[f"TABL_GIPERPARAMETRY_TIK{sfx}.md"], f[f"KOEF_OPORY_TIK{sfx}.csv"]


def test_volume_variant_lists_all_regressors_and_coefficients(world, tmp_path):  # noqa: F811
    md, koef = files(world, tmp_path, "o")
    assert "МНК ln RV_{t+h} на константу и ln d0 (RV дня t), ln w0" in md
    assert "sn0 (доля отрицательной полудисперсии дня t" in md and "v0 (ln volume дня t − ln среднего volume дней t−21…t" in md
    assert "| h | якорь | бумаг | строк обучения (среднее) | const | ln d0 | ln w0 | ln m0 | sn0 | v0 |" in md
    assert "ограничены снизу" not in md  # пола у варианта o нет
    assert "25: собственные признаки бумаги (23) + w0 + m0" in md and "**Все значения внутри диапазонов таблицы 2.6: да** (27 из 27" in md
    assert "начальное приближение бустинга | линейная HAR своей бумаги" in md
    rows = {(r["h"], r["якорь"], r["коэффициент"]): r for r in H.rows_of(koef)}
    for lab, b in zip(LABELS["o"], BASES["o"]):
        r = rows[("1", "2025", lab)]
        assert float(r["среднее"]) == pytest.approx(b + 0.08 + SHIFT, abs=1e-6)
        assert float(r["sd (ddof 1)"]) == pytest.approx(H.SD_STEP, abs=1e-6)


def test_sn0_and_v0_columns_are_not_swapped_in_md(world, tmp_path):  # noqa: F811
    md, _ = files(world, tmp_path, "o")
    line = next(x for x in md.splitlines() if x.startswith("| h1 | 2025 |"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    want = [f"{b + 0.08 + SHIFT:.3f}" for b in BASES["o"]]
    assert [c.split(" ")[0] for c in cells[4:]] == want  # const, ln d0, ln w0, ln m0, sn0, v0


def test_floor_variant_names_the_floor(world, tmp_path):  # noqa: F811
    md, _ = files(world, tmp_path, "p", floor=0.001)
    assert "ограничены снизу 1-м процентилем" in md and "| ln m0 | sn0 |" in md and "v0" not in md.split("## Коэффициенты")[1]


def test_lags_variant_has_seven_coefficients(world, tmp_path):  # noqa: F811
    md, koef = files(world, tmp_path, "l")
    assert "ln d1 (RV дня t−1), ln d2 (RV дня t−2)" in md
    assert {r["коэффициент"] for r in H.rows_of(koef)} == set(LABELS["l"]) | {"n_train"}


def test_meta_variant_must_match_registry(world, tmp_path):  # noqa: F811
    H.write_cells(tmp_path / "c", stage="T12_17o", edit=lambda m: edit_of("o")(m) or m.update(var="p"))
    with pytest.raises(ValueError, match="в мете вариант"):
        H.build(world, root=tmp_path / "c", stage="T12_17o")


def test_number_of_coefficients_must_match_registry(world, tmp_path):  # noqa: F811
    H.write_cells(tmp_path / "c", stage="T12_17o", edit=lambda m: edit_of("o")(m) or m.update(har_final=m["har_final"][:-1]))
    with pytest.raises(ValueError, match="коэффициентов 5, регрессоров 5 \\+ константа"):
        H.build(world, root=tmp_path / "c", stage="T12_17o")


def scenario(w, m, tmp):
    md = files_with(w, tmp, m)
    H.write_cells(tmp / "bad", stage="T12_17o", edit=lambda c: edit_of("o")(c) or c.update(var="p"))
    try:
        H.build(w, mod=m, root=tmp / "bad", stage="T12_17o")
    except ValueError as e:
        assert "в мете вариант" in str(e)
    else:
        raise AssertionError("вариант меты не сверен с реестром")  # не pytest.fail: `killed` ловит только Exception
    line = next(x for x in md.splitlines() if x.startswith("| h1 | 2025 |"))
    cells = [c.strip().split(" ")[0] for c in line.strip("|").split("|")]
    assert cells[-2:] == [f"{0.05 + 0.08 + SHIFT:.3f}", f"{0.7 + 0.08 + SHIFT:.3f}"]  # sn0, v0
    assert "v0 (ln volume дня t" in md
    assert "МНК ln RV_{t+h} на константу и ln d0 (RV дня t), ln w0 (среднее RV дней t−4…t), ln m0 (среднее RV дней t−21…t), sn0" in md


def files_with(w, tmp, m):
    H.write_cells(tmp / "c", stage="T12_17o", edit=edit_of("o"))
    return H.build(w, mod=m, root=tmp / "c", stage="T12_17o")["TABL_GIPERPARAMETRY_TIK__T12_17o_T2p.md"]


CASES = [("order_swapped", "st12_stages.py", '"o": ["d0", "w0", "m0", "sn0", "v0"]', '"o": ["d0", "w0", "m0", "v0", "sn0"]'),
         ("v0_mapped_to_sn0", "tabl_baza.py", '"v0": V0}', '"v0": EXT11["s"]}'),
         ("meta_variant_not_checked", "tabl_baza.py", 'if meta.get("var") != ST12[stage]["var"]:', "if False:")]


def test_scenario_passes_on_real_package(world, tmp_path):  # noqa: F811
    scenario(world, tabl_run, tmp_path)


@pytest.mark.parametrize("name,fname,old,new", CASES, ids=[c[0] for c in CASES])
def test_mutant_is_caught(world, tmp_path, name, fname, old, new):  # noqa: F811
    pkg = HH.mutant(tmp_path / "m", fname, old, new)
    assert H.killed(scenario, world, HH.mod(pkg, "tabl_run"), tmp_path)
