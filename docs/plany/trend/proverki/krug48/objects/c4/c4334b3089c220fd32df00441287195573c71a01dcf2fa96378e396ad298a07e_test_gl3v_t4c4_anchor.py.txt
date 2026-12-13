"""Р4-T4C4: якорь `lr` (ln среднего факта по последним 250 закрытым парам бумаги на дату d; закрыта пара с t⁺ ≤ d) — известный ответ, PIT, мутанты.

Мутации: закрытой считается и пара с t⁺ в ближайшую неделю после d («закрыто + 1»); окно не ограничено 250 парами; минимум закрытых пар снят.
"""
import numpy as np
import pandas as pd

from tests.gl3v_t4c4_helpers import H2, caught, mutant, real

FR = real("frame")


def _frame(n: int = 600) -> pd.DataFrame:
    d = pd.bdate_range("2017-01-02", periods=n + 5)
    y = np.exp(np.random.default_rng(3).normal(-8, 0.5, n))
    return pd.DataFrame({"date": d[:n], "ticker": "AAA", "y": y, "tp": d[5:n + 5]})


def test_anchor_known_answer_last_k_closed_pairs():
    fr = _frame()
    lr = FR.anchor(fr)
    i = 400
    closed = np.flatnonzero((fr["tp"] <= fr["date"].iloc[i]).to_numpy())
    assert len(closed) == i - 4  # пары j с j + 5 ≤ i
    want = np.log(fr["y"].to_numpy()[closed[-FR.K_ANCH:]].mean())
    assert np.isclose(lr[i], want, rtol=0, atol=1e-12)
    assert np.isnan(lr[:FR.MIN_ANCH + 4]).all() and np.isfinite(lr[FR.MIN_ANCH + 5:]).all(), "меньше 120 закрытых пар — NaN"


def _perturb_future(fr: pd.DataFrame, i: int) -> pd.DataFrame:
    """Факт пар с t⁺ > d_i заменён: на значение якоря в строке i не влияет."""
    f2 = fr.copy()
    late = (fr["tp"] > fr["date"].iloc[i]).to_numpy()
    f2.loc[late, "y"] = 1e-2
    return f2


def test_anchor_pit_future_pairs_do_not_change_value_and_closed_plus_one_caught():
    fr = _frame()
    i = 400
    f2 = _perturb_future(fr, i)
    assert FR.anchor(fr)[i] == FR.anchor(f2)[i]
    m = mutant("frame", ("n = np.searchsorted(tp, d, side=\"right\")", "n = np.searchsorted(tp, d + np.timedelta64(7, \"D\"), side=\"right\")"), tag="plus_week")

    def check():
        assert m.anchor(fr)[i] == m.anchor(f2)[i]
    assert caught(check), "«закрыто + 1» в якоре не поймано"


def test_anchor_window_is_last_k_and_min_count_mutants_caught():
    fr = _frame()
    i = 500
    f2 = fr.copy()
    f2.loc[:100, "y"] = 1.0  # пары старше окна 250
    assert abs(FR.anchor(fr)[i] - FR.anchor(f2)[i]) < 1e-9, "окно: старые пары не входят (разность — только накопление float в cumsum)"
    m = mutant("frame", ("np.maximum(n - k, 0)", "np.zeros_like(n)"), tag="no_window")
    assert abs(m.anchor(fr)[i] - m.anchor(f2)[i]) > 1e-3, "мутант «окно не ограничено» не отличим"
    m2 = mutant("frame", ("np.where(n >= kmin,", "np.where(n >= 0,"), tag="no_min")
    assert np.isnan(FR.anchor(fr)[10]) and np.isfinite(m2.anchor(fr)[10]), "мутант «без минимума закрытых пар» не отличим"


def test_anchor_per_ticker_independent_and_rejects_nonmonotone_tp():
    fr = H2.synth_frame(0)
    lr = FR.anchor(fr)
    one = fr[fr["ticker"] == "AAA"].reset_index(drop=True)
    assert np.array_equal(np.nan_to_num(lr[(fr["ticker"] == "AAA").to_numpy()]), np.nan_to_num(FR.anchor(one)))
    bad = _frame()
    bad.loc[300, "tp"] = bad["date"].iloc[10]
    try:
        FR.anchor(bad)
    except Exception as e:  # noqa: BLE001
        assert "t⁺" in str(e)
    else:
        raise AssertionError("немонотонный t⁺ принят")
