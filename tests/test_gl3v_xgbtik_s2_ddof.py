"""xgbtik st10 / st11 / st12 / st14: s² (дисперсия остатков ln RV, основа поправки форм Т2) считается с ddof = 1 — в каждой из трёх ступеней, а не только тестом другой ступени.

Замечание проверяющего (`proverki/VERIFY_TIK_T16.md`, мутант B6): ddof = 0 в `cell._var` не ловился тестами st10 / st11 — только `st12_cell::test_floor_is_lower_only…`.
Независимый ответ: остатки считаются из прогноза `oracle` своей ступени (xgboost напрямую, МНК опоры, циклы numpy), дисперсия — `np.var(..., ddof=1)` по строкам с rv > 0;
s²-обуч — на строках итоговой модели (t⁺ раньше 1 января Y), s²-вал — на валидационных строках модели без года Y−1 (даты остатков валидации `res`).
Проверены три ячейки каждой ступени: нулевая (опора без деревьев), настроечная и итоговая. Мутанты (копии пакета): ddof = 0 в общей `cell._var`; ddof = 0 на месте вызова в
нулевой ячейке (s²-обуч и s²-вал) каждой ступени, в настроечной и итоговой (s²-вал), в общей итоговой `_final` (s²-обуч деревьев); ddof = 2.
"""
from __future__ import annotations

import shutil
import sys
import importlib

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st10_helpers as T10
import test_gl3v_xgbtik_st11_helpers as T11
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_helpers as T14

from models_v2.gl3v.xgbtik import consts

EPS = consts.EPS
FAMILIES = ("st10", "st11", "st12", "st14")  # st14 — ступени круга 6 (замечание VERIFY_TIK_T18, мутант M10)
N_FIN = 4  # деревьев в итоговой ячейке (как в тестах ступеней)


def adapters(fam: str) -> dict:
    """Всё, что различает ступени: панель, колонки, имена ячеек, независимый пересчёт (прогноз строк, строки, опора строк) для года-границы и числа деревьев."""
    if fam == "st10":
        return {"panel": T10.spanel, "cols": T10.COLS, "stages": ("T15_0", "T15_5", "T12_15"), "jan": T10.jan,
                "orc": lambda df, g, p, n: (lambda r: (r[0], r[1], r[4]))(T10.oracle(df, "BBB", 5, g, T10.TREE, p, n))}
    if fam == "st11":
        return {"panel": lambda: T11.spanel("s"), "cols": T11.COLS, "stages": T11.STAGE["s"], "jan": T11.jan,
                "orc": lambda df, g, p, n: (lambda r: (r[0], r[1], r[5]))(T11.oracle(df, "BBB", 5, g, T11.TREE["s"], p, n, "s"))}
    if fam == "st14":  # круг 6: опора с границами v0 и полом (gp), панель со спайками объёма; прогноз и опора строк — oracle14 (опора строк валидации — с границами)
        return {"panel": T14.spike_panel, "cols": T12.COLS, "stages": T14.STAGE["gp"], "jan": T12.jan,
                "orc": lambda df, g, p, n: (lambda r: (r[0], r[1], r[5]))(T14.oracle14(df, "BBB", 5, g, T14.TREE, p, n, "gp"))}
    return {"panel": lambda: T12.spanel("o"), "cols": T12.COLS, "stages": T12.STAGE["o"], "jan": T12.jan,
            "orc": lambda df, g, p, n: (lambda r: (r[0], r[1], r[5]))(T12.oracle(df, "BBB", 5, g, T12.TREE, p, n, "o"))}


def s2(d, fit, mask, ddof=1) -> float:
    """Дисперсия остатков ln(RV + EPS) − fit по строкам mask с rv > 0 (независимо от кода пакета)."""
    y5 = d["y5"].to_numpy()
    ok = mask & (y5 > 0)
    return float(np.var((np.log(y5 + EPS) - fit)[ok], ddof=ddof))


def expected(a: dict, df, pt: int, n: int, trees: bool) -> tuple:
    """(s²-обуч, s²-вал) независимо: деревья (pred) или одна опора (base) — год-граница 2018 для итога и 2017 для модели без года Y−1; res — даты валидации."""
    grid = H.GRID[pt]
    p18, d18, b18 = a["orc"](df, 2018, grid, n)
    p17, d17, b17 = a["orc"](df, 2017, grid, n)
    f18, f17 = (p18.to_numpy() if trees else b18), (p17.to_numpy() if trees else b17)
    fin = (d18["tp5"] < a["jan"](2018)).to_numpy()
    return s2(d18, f18, fin), (d17, f17)


def check_cell(a: dict, df, meta: dict, res, pt: int, n: int, trees: bool, what: str) -> None:
    s_tr, (d17, f17) = expected(a, df, pt, n, trees)
    val = d17["date"].isin(res["date"]).to_numpy()
    s_va = s2(d17, f17, val)
    assert meta["s2_tr"] == pytest.approx(s_tr, rel=1e-9), f"{what}: s²-обуч"
    assert meta["s2_val"] == pytest.approx(s_va, rel=1e-9), f"{what}: s²-вал"
    assert abs(s2(d17, f17, val, ddof=0) / s_va - 1.0) > 1e-4  # условие теста: ddof = 0 отличим от ddof = 1 на этой выборке


def scenario(fam: str, cm) -> None:
    """Нулевая, настроечная и итоговая ячейки ступени `fam` (модуль ячеек `cm`) против независимого пересчёта s²."""
    a = adapters(fam)
    df, (z, t, f) = a["panel"](), a["stages"]
    _, meta, res = cm.zero_cell(df, z, "BBB", 5, 2018, a["cols"])
    check_cell(a, df, meta, res, 0, 1, False, f"{fam} нулевая")
    _, meta, res = cm.tune_cell(df, t, "BBB", 5, 2018, a["cols"], H.GRID, 1, H.TEST_NS)
    check_cell(a, df, meta, res, meta["point"], meta["n_estimators"], True, f"{fam} настройка")
    _, meta, res = cm.final_cell(df, f, "BBB", 5, 2018, a["cols"], H.GRID, 0, N_FIN, 1, True)
    check_cell(a, df, meta, res, 0, N_FIN, True, f"{fam} итог")


@pytest.mark.parametrize("fam", FAMILIES)
def test_real_package_s2_uses_ddof_one(fam):
    scenario(fam, importlib.import_module(f"models_v2.gl3v.xgbtik.{fam}_cell"))


def mutant_all(tmp_path, fname: str, old: str, new: str):
    """Как `H.mutant`, но заменяет ВСЕ вхождения (настроечная и итоговая ячейки содержат одну и ту же строку)."""
    name = f"xgbtik_mut_{next(H._COUNTER)}"
    dst = tmp_path / name
    shutil.copytree(H.PKG, dst, ignore=shutil.ignore_patterns("__pycache__"))
    f = dst / fname
    src = f.read_text()
    if old not in src:
        pytest.fail(f"фрагмент мутации не найден в {fname}: {old!r}")
    f.write_text(src.replace(old, new))
    sys.path.insert(0, str(tmp_path))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(tmp_path))


def caught(fam: str, pkg) -> bool:
    try:
        scenario(fam, H.mod(pkg, f"{fam}_cell"))
    except AssertionError as e:  # ловит именно расхождение s² (а не побочное падение ячейки)
        return "s²" in str(e)
    return False


VAR = "return float(np.var((y - yhat)[ok], ddof=1)) if ok.sum() > 1 else float(\"nan\")"
ZERO_TR = "cell._var(c.rv[c.fin], c.y[c.fin], c.bfin[0](c.fin))"
ZERO_VA = "cell._var(c.rv[c.va], c.y[c.va], yv)"
VAL_LINE = "    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)\n"
LEVEL = "float(np.var((%s)[%s > 0]))"  # ddof = 0 на месте вызова


@pytest.mark.parametrize("fam", FAMILIES)
@pytest.mark.parametrize("ddof", ["0", "2"])
def test_mutant_ddof_in_shared_var_is_caught_in_every_stage(tmp_path, fam, ddof):
    pkg = H.mutant(tmp_path, "cell.py", "ddof=1", f"ddof={ddof}")
    assert caught(fam, pkg), f"{fam}: ddof={ddof} в cell._var не пойман"


@pytest.mark.parametrize("fam", FAMILIES)
def test_mutant_ddof_zero_at_call_site_in_zero_cell_is_caught(tmp_path, fam):
    fn = f"{fam}_cell.py"
    pkg = H.mutant(tmp_path / "a", fn, ZERO_TR, LEVEL % ("c.y[c.fin] - c.bfin[0](c.fin)", "c.rv[c.fin]"))
    assert caught(fam, pkg), f"{fam}: s²-обуч нулевой ячейки с ddof = 0 не пойман"
    pkg = H.mutant(tmp_path / "b", fn, ZERO_VA, LEVEL % ("c.y[c.va] - yv", "c.rv[c.va]"))
    assert caught(fam, pkg), f"{fam}: s²-вал нулевой ячейки с ddof = 0 не пойман"


@pytest.mark.parametrize("fam", FAMILIES)
def test_mutant_ddof_zero_at_call_site_in_tune_and_final_val_is_caught(tmp_path, fam):
    pkg = mutant_all(tmp_path, f"{fam}_cell.py", VAL_LINE, "    s2_val = " + LEVEL % ("c.y[c.va] - yv", "c.rv[c.va]") + "\n")
    assert caught(fam, pkg), f"{fam}: s²-вал настроечной / итоговой ячейки с ddof = 0 не пойман"


@pytest.mark.parametrize("fam", FAMILIES)
def test_mutant_ddof_zero_in_shared_final_train_is_caught(tmp_path, fam):
    old = "s2_tr = cell._var(rv[fin], y[fin], bst.predict(_mk(df, fin, cols, bfin), iteration_range=(0, n)))"
    new = "s2_tr = float(np.var((y[fin] - bst.predict(_mk(df, fin, cols, bfin), iteration_range=(0, n)))[rv[fin] > 0]))"
    pkg = H.mutant(tmp_path, "st7_cell.py", old, new)
    assert caught(fam, pkg), f"{fam}: s²-обуч деревьев (st7_cell._final) с ddof = 0 не пойман"
