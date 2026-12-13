"""Р5-C6H5, G7: S1 h1 (коэффициенты по шагам) воспроизводит ряд `T1s.S1.KL0.dev.h1` побитно; только dev."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t4c6 import h5_g as G, h5_s1 as S1


@pytest.fixture(scope="module")
def real():
    p = data.load("dev", "diss", fill="median")
    models, lnf = S1.s1_models(p)
    return p, models, lnf


def _f(lnf):
    d = lnf[lnf["date"].dt.year >= 2017]
    return d.assign(f=np.clip(np.exp(d["lnf"].to_numpy()), 1e-10, None))[["date", "ticker", "f"]]


def _compare(mine):
    ref = pd.read_parquet(G.S1_PARQUET)
    m = ref.merge(mine, on=["date", "ticker"], how="outer", suffixes=("", "_my"), indicator=True)
    return m, len(ref)


def test_s1_reproduces_series_bitwise_on_dev(real):
    p, models, lnf = real
    assert p["date"].max() <= pd.Timestamp("2021-12-31")  # только dev
    m, n = _compare(_f(lnf))
    assert (m["_merge"] == "both").sum() == n == len(_f(lnf))
    assert np.array_equal(m["f"].to_numpy(), m["f_my"].to_numpy())
    assert sorted(models) == [2016, 2017, 2018, 2019, 2020, 2021]


def test_mutant_coefficients_of_neighbour_year_not_bitwise(real):
    """Известный ответ различает годы: коэффициенты соседнего шага дают другой ряд — сверка побитно это ловит."""
    p, models, lnf = real
    sh = lnf.copy()
    sh["step"] = sh["step"] - 1
    (c0, i0), (c1, i1) = models[2019], models[2018]
    assert not (np.array_equal(c0, c1) and i0 == i1)
    from models_v2.gl3v.t1s import s_calc as S
    X, _ = S.x_of(p, "har3")
    d = p.reset_index(drop=True)
    r = (d["date"].dt.year == 2019).to_numpy()
    mine = _f(lnf)
    alt = pd.DataFrame({"date": d.loc[r, "date"], "ticker": d.loc[r, "ticker"], "lnf": X[r] @ c1 + i1})
    alt = alt.assign(f=np.clip(np.exp(alt["lnf"].to_numpy()), 1e-10, None))[["date", "ticker", "f"]]
    mixed = pd.concat([mine[mine["date"].dt.year != 2019], alt])
    m, _ = _compare(mixed)
    both = m["_merge"] == "both"
    assert not np.array_equal(m.loc[both, "f"].to_numpy(), m.loc[both, "f_my"].to_numpy())
