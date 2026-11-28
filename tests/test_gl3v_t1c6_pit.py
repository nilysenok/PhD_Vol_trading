"""T1 цикл 6: PIT — параметры дня d только по парам с t⁺ ≤ d; мутанты «закрыто + 1», границы групп по всей выборке, режим дня d + 1 ловятся."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1c6 import c6_calc as C
from tests.test_gl3v_t1c6_calc import make


def _row(df: pd.DataFrame, c: np.ndarray, d) -> np.ndarray:
    return c[(df["date"] == d).to_numpy()]


def _setup(n: int = 700) -> tuple:
    df, z = make(n=n)
    return df, z, df["date"].drop_duplicates().iloc[400]


def _bump_unclosed_next(df: pd.DataFrame, d) -> pd.DataFrame:
    """Утраивает y у пар, чья цель закрывается сразу после d (t⁺ в (d; d + 3 дня]): в пул дня d они входить не должны."""
    m = (df["tp"] > d) & (df["tp"] <= d + pd.Timedelta(days=3))
    assert m.sum() > 0
    out = df.copy()
    out.loc[m, "rv"] = out.loc[m, "rv"] * 3.0
    return out


def test_closed_plus_one_unchanged_honest_and_caught_as_mutant(monkeypatch):
    df, z, d = _setup()
    base = _row(df, C.factor(df, z, 3), d)
    bumped = _bump_unclosed_next(df, d)
    assert np.array_equal(base, _row(bumped, C.factor(bumped, z, 3), d))  # честный путь: пары t⁺ > d не видны
    monkeypatch.setattr(C, "n_closed", lambda tps, u: int(np.searchsorted(tps, u + np.timedelta64(3, "D"), side="right")))
    assert not np.array_equal(_row(df, C.factor(df, z, 3), d), _row(bumped, C.factor(bumped, z, 3), d))


def test_group_edges_use_only_closed_pairs_and_whole_sample_mutant_caught(monkeypatch):
    df, z, d = _setup()
    zf = z.copy()
    zf[zf.index > d] = zf[zf.index > d] + 5.0  # режим будущих дат
    assert np.array_equal(_row(df, C.factor(df, z, 3), d), _row(df, C.factor(df, zf, 3), d))
    state = {}
    monkeypatch.setattr(C, "edges", lambda zs, ng: np.quantile(state["all"], [k / ng for k in range(1, ng)]))  # мутант: границы по всей выборке
    state["all"] = z.to_numpy()
    a = _row(df, C.factor(df, z, 3), d)
    state["all"] = zf.to_numpy()
    assert not np.array_equal(a, _row(df, C.factor(df, zf, 3), d))


def test_regime_of_day_d_ignores_mrv_after_d_and_shift_mutant_caught(monkeypatch):
    mrv = pd.Series(np.random.default_rng(3).uniform(1, 2, 100), index=pd.bdate_range("2017-01-02", periods=100))
    k = 60
    m2 = mrv.copy()
    m2.iloc[k + 1:] = 99.0
    assert C.regime(mrv, 22).iloc[k] == C.regime(m2, 22).iloc[k]
    mut = lambda m, w: np.log(m.rolling(w).mean().shift(-1))  # режим дня d берёт MRV дня d + 1
    assert mut(mrv, 22).iloc[k] != mut(m2, 22).iloc[k]


def test_factor_row_independent_of_rows_after_date_on_real_dev_frame():
    """Реальный ряд: множитель дат ≤ 2019 не меняется от обрезки кадра датой 2019-12-31 (пары t⁺ ≤ d лежат внутри обрезки)."""
    from models_v2.gl3v.t1c6 import c6_tables as TB
    raw, mrv = TB.inputs("dev")
    cut = raw[raw["date"] <= "2019-12-31"].reset_index(drop=True)
    z = C.regime(mrv, 22)
    assert raw["date"].max() <= pd.Timestamp("2021-12-31") and mrv.index.max() <= pd.Timestamp("2021-12-31")
    full_c = C.factor(raw, z, 3)[: len(cut)]
    assert np.array_equal(C.factor(cut, z, 3), full_c) and (full_c != 1.0).any()
