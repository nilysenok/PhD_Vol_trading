"""Р5-T4C5R: входы счёта на реальных рядах dev — только форма и тождества, без метрик кандидатов (регистрация — до счёта).

B0 и к1 пересчитанные из каналов совпадают побитно с рядами единиц цикла 4 (`T4C4H<h>.unit_h<h>_O.pkl`); ступени и слои на реальном B0 возвращают конечные ряды той же длины. Нет файла — skip.
"""
import pickle
from functools import lru_cache

import numpy as np
import pytest

from models_v2.gl3v.t4c4 import run as RUN4
from models_v2.gl3v.t4c5 import ladder as LD, run_chain as RC, run_in as RI, run_lam as RL

NEED = [RUN4.unit_path(h) for h in LD.HS]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEED), reason="нет единиц цикла 4")
KEY = {1: "F", 5: "B0", 22: "B0"}


@lru_cache(maxsize=None)
def ctx(h):
    return RI.load(h)


@lru_cache(maxsize=None)
def unit4(h):
    with open(RUN4.unit_path(h), "rb") as f:
        return pickle.load(f)


@pytest.mark.parametrize("h", LD.HS)
def test_b0_c1k_and_key_equal_cycle4_bitwise(h):
    c, u = ctx(h), unit4(h)
    assert np.array_equal(c["b0"], np.asarray(u["series"][KEY[h]])) and np.array_equal(c["c1k"], np.asarray(u["series"]["C1k"]))
    assert (c["key"][["date", "ticker", "y", "tp"]].reset_index(drop=True).equals(u["key"][["date", "ticker", "y", "tp"]].reset_index(drop=True)))
    assert c["key"]["tp"].max() <= RI.DEV_END and c["scope"] == "dev" and c["calibrated"] == (h == 5)


def test_h5_error_frame_is_h1_b0_series():
    e = ctx(5)["err"]
    assert np.array_equal(e["lf"].to_numpy(), ctx(1)["b0"]) and len(e) == len(ctx(1)["key"])


@pytest.mark.parametrize("h", LD.HS)
def test_steps_controls_and_layers_run_on_real_b0_finite_same_length(h):
    c = ctx(h)
    for nm in (*LD.steps(h), *(x for _, _, cs in LD.SLOTS[h] for x in cs)):
        if h == 22 and nm in ("Z2", "Z2t") and "mhat" not in c:
            RC.mhat_of(c)
        out = RC.apply(c, nm, c["b0"])
        assert out.shape == c["b0"].shape and np.isfinite(out).all(), nm
    for k in (*LD.LAYERS[h], LD.LAM_CTRL):
        out = RL.layer(c, k, c["b0"])
        assert out.shape == c["b0"].shape and np.isfinite(out).all(), k
