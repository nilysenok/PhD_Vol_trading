"""Р4-T2019H, гейт Y5: гибрид h1 — ряд теста 2019 (не полной выборки): канал B0 = L из теста 2019, независимый пересчёт D1, оценка только на 2019."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2019 import calc, hyb, spec
from models_v2.gl3v.t4 import c1_fit as F
from models_v2.gl3v.t4c4 import t2019h

EDGE = pd.Timestamp("2018-12-31")
# Р7-T8: это ряд ЗАКРЫТОГО цикла 4 (полная выборка, ежемесячные переобучения), а не канал гибрида действующего выпуска FIX: тест 2019 сравнивает свой ряд именно с ним и от R8 не зависит.
# Канал выпуска (блок `hybrid` манифеста) здесь не используется; защита от смены выпуска — снимок `T2019_FIX_SNAP.json` (`tests/test_gl3v_t2019_snap.py`).
FULL = spec.ROOT / "data/regen/gl3v/T4/T4C4K.full_h1.parquet"


@pytest.fixture(scope="module", autouse=True)
def _real_registry_guard():
    before = hashlib.sha256(reestr.REESTR.read_bytes()).hexdigest()
    yield
    assert hashlib.sha256(reestr.REESTR.read_bytes()).hexdigest() == before, "тест листа T2019H изменил боевой REESTR.csv"


@pytest.fixture(scope="module")
def real():
    lu = hyb.l_unit(spec.all_units())
    _, fr = calc.unit_row(lu)
    tp, m10 = t2019h.load_inputs()
    return fr[0], tp, m10, t2019h.hybrid_frame(fr[0], tp, m10)


def _oracle(pf: pd.DataFrame) -> np.ndarray:
    """Независимый пересчёт D1 шага 2019: одна подгонка на парах t⁺ ≤ 2018-12-31 со состоянием, без `d1_walk` и `wf`."""
    x, lf0, y = (pf[c].to_numpy(float) for c in ("xD", "lf0", "y"))
    tr = np.flatnonzero(((pf["tp"] <= EDGE) & np.isfinite(x)).to_numpy())
    te = np.flatnonzero((pf["date"].dt.year == 2019).to_numpy())
    mu, sd = F.std_fit(x[tr][:, None])
    Xt = np.c_[np.ones(len(tr)), F.std_apply(x[tr][:, None], mu, sd)]
    g = F.fit_point(Xt, y[tr] / np.exp(lf0[tr]), F.LAM)
    ln_a, _ = F.apply_s(Xt @ g, np.c_[np.ones(len(te)), F.std_apply(x[te][:, None], mu, sd)] @ g)
    return np.where(np.isfinite(x[te]), lf0[te] + ln_a, lf0[te])


def test_hybrid_equals_independent_oracle_and_not_full_series(real):
    lframe, tp, m10, h = real
    pf = t2019h.pair_frame(lframe, tp, m10)
    assert np.allclose(np.log(h["f"].to_numpy()), _oracle(pf), rtol=0, atol=1e-12)
    full = pd.read_parquet(FULL, columns=["date", "ticker", "f_F"], filters=[("date", "<=", pd.Timestamp("2019-12-31"))])
    m = h.merge(full, on=["date", "ticker"])
    assert len(m) == len(h) == 4284
    assert not np.allclose(np.log(m["f_F"]), np.log(m["f"]), atol=1e-6)  # ряд полной выборки (ежемесячные переобучения, видит 2019) — другой
    mutant = h.assign(f=m["f_F"].to_numpy())  # мутант «ряд full вместо теста 2019»
    assert not np.allclose(np.log(mutant["f"]), _oracle(pf), atol=1e-6)


def test_b0_is_t2019_lgb_series_bitwise_and_estimation_only_2019(real):
    lframe, _, _, h = real
    src = pd.read_parquet(spec.OUT_DATA / "T2019.LGB.both_h1.parquet").sort_values(["date", "ticker"]).reset_index(drop=True)
    l19 = lframe[pd.to_datetime(lframe["date"]).dt.year == 2019].sort_values(["date", "ticker"]).reset_index(drop=True)
    assert np.array_equal(l19["f"].to_numpy(), src["f_s0"].to_numpy()) and np.array_equal(l19["rv"].to_numpy(), src["rv"].to_numpy())
    assert (h["date"].dt.year == 2019).all() and h["ticker"].nunique() == 17 and np.array_equal(h["rv"].to_numpy(), src["rv"].to_numpy())
    with pytest.raises(ValueError, match="не на 2019"):  # оценка не на 2019 (кадр с чужими годами) отказывает
        calc.aggregate(calc.losses([lframe]))


def test_hybrid_numbers_are_two_aggregations_on_4284_rows(real):
    h = real[3]
    r = calc.row_of(spec.hyb_units()[0], [h])
    assert r["n"] == 4284 and r["n_tickers"] == 17 and r["seeds"] == 1
    base = calc.aggregate(calc.losses([real[0]], 2019))
    assert r["pool"] != base["pool"] and 0.2 < r["pool"] < 0.4  # не копия базы L; порядок величины шкалы О
    assert r["pool"] == pytest.approx(r["m17"], abs=1e-12)  # равное число строк на бумагу: агрегации совпадают алгебраически
