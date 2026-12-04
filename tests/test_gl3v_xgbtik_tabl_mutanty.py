"""tabl: мутанты генератора (копии пакета во временном каталоге; фрагмент не найден — тест падает).

Каждый сценарий — утверждения на синтетике с известным ответом; он обязан проходить на настоящем пакете и падать на мутанте.
Мутанты: значение вне диапазона помечено «да» (проверка всегда истинна; открытый интервал вместо закрытого — граничные значения «нет»); самое частое значение
посчитано по бумагам вместо якорей; при ничьей берётся большее; версия взята не из VYBOR.csv (константа; картина Б вместо А); `--check` пишет файлы;
sd коэффициентов с ddof = 0; коэффициенты якоря берутся не из того якоря; счётчик n_estimators на границе считает всё, что не меньше границы; направление угла сетки перепутано.
Число, вписанное в текст генератора, ловит сканер (`test_gl3v_xgbtik_tabl_skaner.py`).
"""
from __future__ import annotations

import types

import pytest
import test_gl3v_xgbtik_helpers as HH
import test_gl3v_xgbtik_tabl_helpers as H
from test_gl3v_xgbtik_tabl_helpers import world  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import tabl_run, tabl_vybor

MD, CSV, KOEF = "TABL_GIPERPARAMETRY_TIK__T12_15_T2p.md", "TABL_GIPERPARAMETRY_TIK__T12_15_T2p.csv", "KOEF_OPORY_TIK__T12_15_T2p.csv"
REAL = types.SimpleNamespace(run=tabl_run, vybor=tabl_vybor)


def ns(pkg):
    return types.SimpleNamespace(run=HH.mod(pkg, "tabl_run"), vybor=HH.mod(pkg, "tabl_vybor"))


def s_inside(w, m):
    f = H.build(w, mod=m.run)
    assert "**Все значения внутри диапазонов таблицы 2.6: да** (27 из 27" in f[MD]  # граничные значения (углы диапазонов) — внутри
    H.write_cells(w["tmp"] / "bad", edit=lambda c: c.update(params={**c["params"], "max_depth": 9}) if (c["h"], c["year"]) == (22, 2020) else None)
    f = H.build(w, mod=m.run, root=w["tmp"] / "bad")
    assert "**Все значения внутри диапазонов таблицы 2.6: нет** (26 из 27" in f[MD]
    assert H.pick(f[CSV], "max_depth", "h22")["все внутри диапазона"] == "нет"


def s_units(w, m):
    r = H.pick(H.build(w, mod=m.run)[CSV], "max_depth", "h1")
    assert (r["с ним единиц"], r["всего единиц"], r["единица счёта"]) == ("4", "9", "якорь")


def s_tie(w, m):
    assert H.pick(H.build(w, mod=m.run)[CSV], "max_depth", "h22")["самое частое значение"] == "4"


def s_version(w, m):
    H.write_vybor(w["vybor"], a=("T6_13_a", "T2b"), b=("T12_15", "T2p"))
    H.write_cells(w["root"], "T6_13_a")
    st, fo, ex = m.vybor.resolve(None, None, w["vybor"])
    assert (st, fo, ex) == ("T6_13_a", "T2b", False)
    md = H.build(w, mod=m.run, stage=st, forma=fo, explicit=ex)["TABL_GIPERPARAMETRY_TIK.md"]
    assert "ступень `T6_13_a`, форма прогноза `T2b`" in md


def s_check_readonly(w, m):
    kw = {k: w[k] for k in ("root", "vybor", "general", "grids", "forms", "out")}
    files = m.run.build("T12_15", "T2p", True, **kw)
    assert len(m.run.diff(files)) == len(files)
    assert not w["out"].exists()  # --check ничего не пишет
    m.run.write(files)
    assert m.run.diff(files) == []
    p = next(iter(files))
    p.write_text("правка", encoding="utf-8")
    assert m.run.diff(files) == [p.name] and p.read_text(encoding="utf-8") == "правка"


def s_ddof(w, m):
    r = {(x["h"], x["якорь"], x["коэффициент"]): x for x in H.rows_of(H.build(w, mod=m.run)[KOEF])}[("5", "2019", "ln d0")]
    assert float(r["sd (ddof 1)"]) == pytest.approx(H.SD_STEP, abs=1e-6)


def s_anchor(w, m):
    r = {(x["h"], x["якорь"], x["коэффициент"]): float(x["среднее"]) for x in H.rows_of(H.build(w, mod=m.run)[KOEF])}
    assert r[("1", "2025", "ln w0")] - r[("1", "2017", "ln w0")] == pytest.approx(0.008, abs=1e-6)


def s_corner(w, m):
    md = H.build(w, mod=m.run)[MD]
    assert "выбрана в 12 из 27 пар (h, якорь) (h1: 3 из 9, h5: 9 из 9, h22: 0 из 9)" in md
    assert "(нижняя граница) — в 22 из 27; обе вместе — 11." in md


CASES = [
    ("inside_always_true", "tabl_gp.py", "    return lo <= v <= hi", "    return True", s_inside),
    ("inside_open_interval", "tabl_gp.py", "    return lo <= v <= hi", "    return lo < v < hi", s_inside),
    ("mode_by_tickers", "tabl_gp.py", "common, out = is_common(cells), {}", "common, out = False, {}", s_units),
    ("tie_takes_larger", "tabl_gp.py", "min(v for v, c in cnt.items() if c == top)", "max(v for v, c in cnt.items() if c == top)", s_tie),
    ("version_constant", "tabl_vybor.py", '(r["stupen"], r["forma"]) for r in rows}', '("T12_15", "T2p") for r in rows}', s_version),
    ("version_picture_b", "tabl_vybor.py", 'if r["kartina"] == kartina]', 'if r["kartina"] != kartina]', s_version),
    ("check_writes", "tabl_run.py", "    return [p.name for p, text in files.items() if not p.exists()",
     "    write(files)\n    return [p.name for p, text in files.items() if not p.exists()", s_check_readonly),
    ("sd_ddof0", "tabl_koef.py", "statistics.stdev(xs)", "statistics.pstdev(xs)", s_ddof),
    ("coef_wrong_anchor", "tabl_koef.py", "row = cells[(h, y)]", "row = cells[(h, years[0])]", s_anchor),
    ("n_lo_counts_all", "tabl_gp.py", 'm["n_estimators"] == lo', 'm["n_estimators"] >= lo', s_corner),
    ("corner_side_swapped", "tabl_gp.py", '"min_child_weight": "hi"', '"min_child_weight": "lo"', s_corner),
]
SCENARIOS = {c[4] for c in CASES}


@pytest.mark.parametrize("scenario", sorted(SCENARIOS, key=lambda f: f.__name__), ids=lambda f: f.__name__)
def test_scenario_passes_on_real_package(world, scenario):
    scenario(world, REAL)


@pytest.mark.parametrize("name,fname,old,new,scenario", CASES, ids=[c[0] for c in CASES])
def test_mutant_is_caught(world, tmp_path, name, fname, old, new, scenario):
    pkg = HH.mutant(tmp_path, fname, old, new)
    assert H.killed(scenario, world, ns(pkg)), f"мутант {name} не пойман"
