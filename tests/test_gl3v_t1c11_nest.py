"""T1 цикл 11: вложения — выключенный механизм даёт основу (побитно или в объявленном допуске), включённый — нет; движок на J1b = ряд цикла 10 побитно; мутанты ловятся. Синтетика."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t1c10 import c10_eng as E0
from models_v2.gl3v.t1c11 import c11_est as E, c11_level as LV, c11_spec as S, c11_tables as TB
from tests.gl3v_t1c11_helpers import T17, mutant, panel


@pytest.fixture(scope="module")
def p17():
    return panel(T17)


@pytest.fixture(scope="module")
def nest(p17):
    return TB.nest_checks(p17, "dev", E.series(p17, "J1b", "dev"))


def test_nest_checks_within_declared_tolerance(nest):
    assert set(nest) == set(S.NEST_TOL) and TB.nest_ok(nest)
    assert nest["J1b_vs_c10"] == 0.0 and nest["Q1_it0_vs_J1b"] == 0.0 and nest["D1_off_vs_D0"] == 0.0  # побитно


def test_mechanisms_are_not_nested_when_on(p17):
    j1b, d0 = E.series(p17, "J1b", "dev"), E.series(p17, "D0", "dev")
    assert TB.gap(E.series(p17, "D1", "dev"), d0) > 1e-4  # уровень c_Y меняет ряд
    assert TB.gap(E.series(p17, "Q1", "dev"), j1b) > 1e-6 and TB.gap(E.series(p17, "P3", "dev"), d0) > 1e-6 and TB.gap(E.series(p17, "G3", "dev"), j1b) > 1e-4
    assert TB.gap(d0, j1b) > 1e-6  # момент обучения (closed против diss) — иная модель


def test_tolerance_is_exceeded_by_mutants(p17, monkeypatch):
    j1b = E.series(p17, "J1b", "dev")
    it1 = mutant(E.f_q1, "for _ in range(maxit):", "for _ in range(maxit + 1):")  # лишняя итерация при «выключенном» IRLS
    monkeypatch.setitem(E.SPEC, "Q1", ("diss", it1, {}))
    assert TB.gap(E.series(p17, "Q1", "dev", maxit=0), j1b) > 0.0
    monkeypatch.undo()
    always = mutant(E.f_ols, "if lev:", "if True:")  # уровень применён и при lev=False
    monkeypatch.setitem(E.SPEC, "D1", ("closed", always, {"lev": True}))
    assert TB.gap(E.series(p17, "D1", "dev", lev=False), E.series(p17, "D0", "dev")) > 0.0
    monkeypatch.undo()
    other = mutant(E.f_ols, "fit.fit(Xtr, yl, tk, \"fe\", None)", "fit.fit(Xtr, yl, tk, \"tick\", None)")  # потикерная модель вместо FE
    monkeypatch.setitem(E.SPEC, "J1b", ("diss", other, {}))
    assert TB.gap(E.series(p17, "J1b", "dev"), E0.series22(p17, "J1b", "dev")) > 1e-6


def test_l1_off_equals_kl6b_and_on_does_not():
    from tests.gl3v_t1c11_helpers import ratio_frame
    df = ratio_frame(ratio=1.5)
    a = LV.rqc(df, q=1.0, rho=float("inf"))
    assert np.abs(np.log(a) - np.log(LV.ref_kl6b(df)["c"].to_numpy())).max() <= 1e-12
    assert np.abs(np.log(LV.rqc(df)) - np.log(a)).max() > 0.05  # предел скорости и обрезка меняют путь
    nolim = mutant(LV.step_limit, "np.clip(target - cur, -rho, rho)", "np.clip(target - cur, -rho, rho) * 0.5")
    assert abs(nolim(1.0, 0.0, float("inf")) - 0.5) < 1e-12  # мутант разрывает вложение при ρ = ∞
