"""Р3-TST3: kal.calc/spec — отказ повторной калибровки, включённая поправка, запрещённый вариант, f·c без переобучения, реестр пар."""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_gl3v_r3t_kal import frame
from tests.gl3v_r3t_helpers import mutant
from models_v2.gl3v.kal import calc, spec


def test_calibrate_multiplies_f_by_factor_and_marks_attrs():
    c = spec.cell("HARJ", 5)
    df = frame(200, e=0.3)
    out = calc.calibrate(df, "KL3", c)
    assert np.allclose(out["f"][100:], df["f"][100:] * np.exp(0.3)) and out.attrs["kal"] == "KL3"
    assert np.array_equal(out["rv"], df["rv"])  # факт не тронут


def test_double_calibration_refused():
    c = spec.cell("HARJ", 5)
    once = calc.calibrate(frame(200), "KL3", c)
    with pytest.raises(spec.AlreadyCalibrated):
        calc.calibrate(once, "KL3", c)


def test_included_cell_refused_and_disallowed_variant_refused():
    with pytest.raises(spec.AlreadyCalibrated):
        calc.calibrate(frame(200), "KL3", spec.cell("HYB", 5))
    with pytest.raises(ValueError):
        calc.calibrate(frame(200), "KL1", spec.cell("GJR", 5))  # у GJR КЛ1–КЛ2 не разрешены


def test_mutant_without_included_check_caught():
    m = mutant("models_v2/gl3v/kal/calc.py", "no_incl", "if c.included or df.attrs.get(\"kal\"):", "if df.attrs.get(\"kal\"):")
    # на реальной ячейке HYB мутант всё равно отказывает (variants пуст) — различие только у ячейки с included=True и вариантами
    c = spec.Cell("X", "x", 5, "k", True, ("KL3",))
    m.calibrate(frame(200), "KL3", c)  # мутант молча калибрует включённую поправку
    with pytest.raises(spec.AlreadyCalibrated):
        calc.calibrate(frame(200), "KL3", c)


def test_reg_pairs_unique_and_every_variant_allowed_has_a_pair():
    pairs = spec.reg_pairs()
    assert len(pairs) == len(set(pairs))
    for c in spec.CELLS:
        for v in c.variants:
            assert (f"KAL.{c.model}.{v}", c.h) in pairs
    assert not any(c.included and c.variants for c in spec.CELLS)


def test_kl6b_registered_where_kl6_is_and_only_with_known_variant():
    from models_v2.gl3v.kal import pit
    for c in spec.CELLS:
        assert set(c.variants) <= set(pit.VARIANTS), c
