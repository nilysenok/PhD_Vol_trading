"""Лист H22, круг 2, П9: известные ответы для срезов D1 («без бумаги», «без года») и D1* выборок бутстрапа (`xgbfix/h22_d1`) на синтетике; мутанты — копии модуля во временном каталоге теста.

Мутанты: D1 подменён на М17 (без бумаги и без года), бумага не исключена, D2 вместо D1 в бутстрапе, год без строк входит в среднее нулём. Замена обязана найтись (`mutant` падает, если фрагмента нет).
"""
from __future__ import annotations

from fractions import Fraction as Fr

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import boot
from models_v2.gl3v.xgbfix import h22_core as C
from models_v2.gl3v.xgbfix import h22_d1 as D1
from tests.test_gl3v_xgbfix_h22_core import TICK, YEARS, exact, syn_L, syn_rows
from tests.test_gl3v_xgbfix_h22_mut import mutant


def d1_oracle(rows, ys, drop=()) -> Fr:
    """D1 по определению на дробях: среднее по годам от средней потери строк года (строки бумаг `drop` не берутся)."""
    sel = [r for r in rows if r[1] in ys and r[0] not in drop]
    return sum(sum(r[2] for r in sel if r[1] == y) / sum(1 for r in sel if r[1] == y) for y in ys) / len(ys)


def assert_slices_known(mod) -> None:
    """Срезы `slices` для модуля `mod` (оригинал или мутант): D1 и М17 без каждой бумаги и без каждого года равны ручному расчёту; D1 ≠ М17 на этом наборе."""
    L, rows = syn_L(), syn_rows()
    s = mod.slices(L, YEARS).set_index(["kind", "key"])
    for k in TICK:
        want_d1, want_m = float(d1_oracle(rows, YEARS, (k,))), float(exact(rows, drop=(k,))["m"])
        assert abs(s.loc[("without_ticker", k), "d1"] - want_d1) < 1e-12, k
        assert abs(s.loc[("without_ticker", k), "m17"] - want_m) < 1e-12, k
        assert abs(want_d1 - want_m) > 1e-6, f"{k}: на синтетике D1 и М17 без бумаги не различимы"
    for y in YEARS:
        rest = tuple(x for x in YEARS if x != y)
        assert abs(s.loc[("without_year", str(y)), "d1"] - float(d1_oracle(rows, rest))) < 1e-12, y
        assert abs(s.loc[("without_year", str(y)), "m17"] - float(exact(rows, rest)["m"])) < 1e-12, y
        assert abs(float(d1_oracle(rows, rest)) - float(exact(rows, rest)["m"])) > 1e-6, f"{y}: D1 и М17 без года не различимы"


def test_slices_known_answers() -> None:
    assert_slices_known(D1)


def test_d1_loto_columns_and_point_consistency() -> None:
    """D1 без бумаги — на оставшихся 16 бумагах; точка D1 не равна ни одному срезу, а М17 без бумаги совпадает с `C.loto`."""
    L = syn_L()
    t = D1.d1_loto(L, YEARS)
    assert list(t.columns) == ["m17_without", "d1_without"] and list(t.index) == sorted(TICK)
    assert np.allclose(t["m17_without"], C.loto(L, YEARS)["m_without"], rtol=0, atol=1e-12)
    assert (t["d1_without"] - C.d1_of(L, YEARS)).abs().min() > 1e-9


SLICE_MUT = [
    ("d1_podmenen_na_m17_bez_bumagi", 'C.d1_of(L[L["ticker"] != t], years)', "C.subset_m17(q, (t,))"),
    ("d1_podmenen_na_m17_bez_goda", 'float(wy.loc[y, "d1_without"])', 'float(wy.loc[y, "m17_without"])'),
    ("bumaga_ne_isklyuchena", 'C.d1_of(L[L["ticker"] != t], years)', "C.d1_of(L, years)"),
]


@pytest.mark.parametrize(("name", "old", "new"), SLICE_MUT, ids=[m[0] for m in SLICE_MUT])
def test_slice_mutants_are_caught(tmp_path, name, old, new) -> None:
    assert_slices_known(D1)
    with pytest.raises(AssertionError):
        assert_slices_known(mutant(tmp_path, D1, old, new))


def year_panel(counts=(2, 3, 2)) -> pd.DataFrame:
    """17 бумаг × даты: `counts[i]` дат в году YEARS[i] (5-е числа месяцев через два, до 5 дат в году); бумага k пропускает дату t при (3k + 5t) % 7 == 0 — число строк разное; потери различны."""
    dts = [pd.Timestamp(y, 1 + 2 * j, 5) for y, c in zip(YEARS, counts) for j in range(c)]
    rows = [(d, TICK[k], 0.5 + ((7 * k + 11 * t) % 13) / 4.0) for t, d in enumerate(dts) for k in range(17) if (3 * k + 5 * t) % 7 != 0]
    L = pd.DataFrame(rows, columns=["date", "ticker", "a"])
    return L.assign(rv=1.0, year=L["date"].dt.year, b=L["a"])


def oracle_stars(L: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    """D1* по явным индексам: выборка — строки дат с кратностью, D1 — `C.d1_of` (годовой пул, среднее по присутствующим годам)."""
    dts = np.sort(L["date"].unique())
    by = {d: L[L["date"] == d] for d in dts}
    return np.array([C.d1_of(pd.concat([by[dts[i]] for i in row]), YEARS) for row in idx])


def d1_stars_of(mod, L: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    A, _, P, _ = boot.wide(L)
    dts = np.sort(L["date"].unique())
    W = np.stack([np.bincount(r, minlength=len(dts)) for r in idx]).astype(float)
    return mod.d1_star(W, A, P, mod.year_masks(dts, YEARS))


def assert_d1_star_known(mod) -> None:
    """D1* выборок равна D1 таблицы, собранной из выбранных дат (с кратностью), в том числе у выборок, где целый год не выбран."""
    L = year_panel()
    idx = boot.stationary_indices(len(np.unique(L["date"])), 1, 300, np.random.default_rng(3))
    got, want = d1_stars_of(mod, L, idx), oracle_stars(L, idx)
    assert np.allclose(got, want, rtol=0, atol=1e-12, equal_nan=False)
    dts = np.sort(L["date"].unique())
    miss = [len(set(pd.DatetimeIndex(dts[r]).year)) < 3 for r in idx]
    assert sum(miss) >= 5, "в выборках должны встречаться выборки без целого года, иначе правило «год без строк не входит» не проверено"


def test_d1_star_known_answer() -> None:
    assert_d1_star_known(D1)


def test_d1_star_all_dates_once_equals_point() -> None:
    """Каждая дата по одному разу — D1* равна D1 таблицы (точке), а не среднему по строкам."""
    L = year_panel()
    n = len(np.unique(L["date"]))
    x = d1_stars_of(D1, L, np.arange(n)[None, :])[0]
    assert abs(x - C.d1_of(L, YEARS)) < 1e-12 and abs(x - float(L["a"].mean())) > 1e-3


STAR_MUT = [
    ("d2_vmesto_d1", "year_val.sum(axis=1) / np.maximum(n, 1)", "num.sum(axis=1) / den.sum(axis=1)"),
    ("god_bez_strok_vhodit_nulyom", "ok = den > 0", "ok = den >= 0"),
]


@pytest.mark.parametrize(("name", "old", "new"), STAR_MUT, ids=[m[0] for m in STAR_MUT])
def test_d1_star_mutants_are_caught(tmp_path, name, old, new) -> None:
    assert_d1_star_known(D1)
    with pytest.raises(AssertionError):
        assert_d1_star_known(mutant(tmp_path, D1, old, new))


def test_mutant_fragment_missing_fails_loudly(tmp_path) -> None:
    with pytest.raises(AssertionError, match="замена не найдена"):
        mutant(tmp_path, D1, "этого фрагмента нет в модуле", "x")
