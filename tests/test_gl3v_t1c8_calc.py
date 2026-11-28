"""T1 цикл 8: воспроизведение B0 = FINAL h22, известные ответы добавленных регрессоров 66/126/режим, мир с долгой памятью, окно обучения."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.stat import series as SS
from models_v2.gl3v.t1c8 import c8_calc as C, c8_spec as S
from models_v2.gl3v.t1s import s_calc


def test_b0_dev_series_equals_saved_final_h22():
    """G3: режим без добавленных столбцов (FE, блок скачков, КЛ0) на dev даёт ряд `T1-FULL-FINAL` h22 (допуск 1e-12)."""
    mine = C.series(s_calc.panel("dev"), "dev")
    (fix,) = SS.version_frames(SS.find_version(22, "T1-FULL-FINAL", "KL0"), "dev")
    m = mine.merge(fix, on=["date", "ticker"], suffixes=("", "_fix"))
    assert len(m) == len(mine) > 20000 and np.allclose(m["f"], m["f_fix"], rtol=1e-12, atol=0)


def _panel(n: int = 300, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2016-01-04", periods=n)
    return pd.concat([pd.DataFrame({"date": d, "ticker": t, "rv": np.exp(rng.normal(-6 + k, 0.5, n))}) for k, t in enumerate(("A", "B"))], ignore_index=True)


def test_extra_block_known_answer_and_incomplete_windows_are_excluded():
    p = _panel()
    E, ok = C.extra_block(p, ("q66", "s126", "rmax126"))
    a = p[p["ticker"] == "A"].reset_index(drop=True)
    ea, oka = E[: len(a)], ok[: len(a)]
    for i in (146, 200, 299):
        assert abs(ea[i, 0] - np.log(a["rv"][i - 65: i + 1].mean())) < 1e-12  # 66 строк, кончающихся днём d
        assert abs(ea[i, 1] - np.log(a["rv"][i - 125: i + 1].mean())) < 1e-12  # 126 строк
        m22 = a["rv"].rolling(22).mean()
        assert abs(ea[i, 2] - np.log(m22[i] / m22[i - 125: i + 1].max())) < 1e-12  # расстояние до максимума за 126 строк
        assert ea[i, 2] <= 1e-15
    assert not oka[:146].any() and oka[146:].all()  # неполное окно (rmax: 21 + 125 строк) — строка непригодна, без подстановок
    assert C.extra_block(p, ())[0].shape == (len(p), 0)


def _lead(monkeypatch):
    real = C._roll
    monkeypatch.setattr(C, "_roll", lambda p, s, k, fn: real(p, s, k, fn).groupby(p["ticker"], sort=False).shift(-1))  # окно кончается днём d + 1


def test_extra_block_pit_future_rows_do_not_change_past_and_lead_mutant_is_caught(monkeypatch):
    p = _panel()
    q = p.copy()
    q.loc[q.groupby("ticker").cumcount() >= 250, "rv"] *= 7.0
    E, _ = C.extra_block(p, ("q66", "s126", "rmax126"))
    F, _ = C.extra_block(q, ("q66", "s126", "rmax126"))
    early = (p.groupby("ticker").cumcount() < 250).to_numpy()
    assert np.array_equal(E[early], F[early]) and not np.array_equal(E, F)
    _lead(monkeypatch)
    E, _ = C.extra_block(p, ("q66", "s126", "rmax126"))
    F, _ = C.extra_block(q, ("q66", "s126", "rmax126"))
    assert not np.array_equal(E[early], F[early])  # мутант «окно с днём d + 1» ловится


def _world(monkeypatch, n: int = 2300, seed: int = 2, noise: float = 0.0):
    """Мир с известным ответом: ln y = a_i + 0,4·ln RV_m + 0,3·x_extra + 0,1·J; подменяются `design` и `data.pairs`."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2014-01-01", periods=n)
    p = pd.concat([pd.DataFrame({"date": d, "ticker": t}) for t in ("A", "B", "C")], ignore_index=True)
    X = np.column_stack([rng.normal(-6, 0.5, len(p)) for _ in range(3)] + [rng.normal(0, 1, len(p)) for _ in range(5)] + [rng.normal(-6, 0.5, len(p))])
    a = p["ticker"].map({"A": -0.2, "B": 0.1, "C": 0.3}).to_numpy()
    lny = a + 0.4 * X[:, 2] + 0.3 * X[:, 8] + 0.1 * X[:, 3] + noise * rng.standard_normal(len(p))
    monkeypatch.setattr(C, "design", lambda q, names=(): (X if names else X[:, :8], np.ones(len(q), bool)))
    pr = p.assign(y=np.exp(lny), tp=p["date"] + pd.Timedelta(days=30))
    monkeypatch.setattr(data, "pairs", lambda q, h: pr)
    return p


def test_long_memory_world_is_recovered_and_without_the_column_it_is_not(monkeypatch):
    p = _world(monkeypatch)
    fr = C.base_forecast(p, "dev", ("q66",))
    assert np.allclose(np.exp(fr["lnf"]), fr["y"], rtol=1e-7)  # столбец есть → точный прогноз
    assert all(abs(c["b_q66"] - 0.3) < 1e-8 for c in fr.attrs["coef"])
    base = C.base_forecast(p, "dev")
    assert not np.allclose(np.exp(base["lnf"]), base["y"], rtol=1e-3) and fr["step"].min() == 2017  # мутант «столбец не добавлен»; шаг 2016 не считается


def test_training_window_binds_only_with_window_and_uses_last_years(monkeypatch):
    p = _world(monkeypatch, noise=0.1)
    full = C.base_forecast(p, "dev", ("q66",)).groupby("step")["n_train"].first()
    w4 = C.base_forecast(p, "dev", ("q66",), window=4).groupby("step")["n_train"].first()
    assert (w4 <= full).all() and w4[2021] < full[2021] and w4[2017] == full[2017]  # окно 4 года режет только поздние шаги расширяющегося обучения


def test_lag_requires_added_columns():
    import pytest
    with pytest.raises(AssertionError):
        C.base_forecast(pd.DataFrame(), "dev", (), lag=5)
