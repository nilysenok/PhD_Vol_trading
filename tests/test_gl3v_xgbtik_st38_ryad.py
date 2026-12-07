"""ИТ-Л2 (st38_ryad): ряды и потери версии на синтетике с известным ответом; мутанты «loss при rv ≤ 0 не пуст», «v_m17 по году цели», «форма не применена» пойманы."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import consts, ocenka, st38_ryad as R

D = pd.Timestamp
S2V, S2O = 0.4, 0.2  # s²-обуч. версии и опоры (разные: форма применена к каждой своя)
ROWS = [  # ticker, date, tdate, rv, ŷ версии, ŷ опоры
    ("A", "2019-03-01", "2019-03-08", 0.02, math.log(0.01) + 0.1, math.log(0.01)),
    ("A", "2019-03-02", "2019-03-09", 0.04, math.log(0.02), math.log(0.02)),  # суббота: ŷ = опора
    ("A", "2020-05-05", "2020-05-12", 0.0, math.log(0.03), math.log(0.03)),  # rv = 0
    ("A", "2025-12-30", None, None, math.log(0.01), math.log(0.01) - 0.1),  # цель — в январе 2026, из панели
    ("B", "2019-03-01", "2019-03-08", 0.01, math.log(0.02), math.log(0.02) + 0.2),
    ("B", "2025-12-30", None, None, math.log(0.04), math.log(0.04)),
]
TP_RV = pd.DataFrame({"ticker": ["A", "B"], "date": [D("2025-12-30")] * 2, "tp": [D("2026-01-06")] * 2, "rv": [0.03, 0.05]})


def cells(which: int) -> pd.DataFrame:
    s2 = S2V if which == 4 else S2O
    return pd.DataFrame({"ticker": [r[0] for r in ROWS], "date": [D(r[1]) for r in ROWS], "tdate": [D(r[2]) if r[2] else pd.NaT for r in ROWS],
                         "rv": [r[3] if r[3] is not None else np.nan for r in ROWS], "yhat": [r[which] for r in ROWS], "s2_tr": s2, "s2_val": 2 * s2, "s2_v": 3 * s2})


def series(form="T2a") -> pd.DataFrame:
    return R.make_series(cells(4), cells(5), form, TP_RV)


def contract(form="T2a") -> None:
    """Известный ответ на синтетике; любое нарушение — AssertionError."""
    s = series(form)
    assert list(s.columns) == R.SERIES_COLS and len(s) == 6
    assert list(zip(s["ticker"], s["date"].dt.strftime("%Y-%m-%d"))) == sorted((r[0], r[1]) for r in ROWS)
    c = {"T2a": (0.5 * S2V, 0.5 * S2O), "exp": (0.0, 0.0), "T2v": (1.5 * S2V, 1.5 * S2O)}[form]
    exp_f = [math.exp(r[4] + c[0]) for r in ROWS]
    exp_o = [math.exp(r[5] + c[1]) for r in ROWS]
    np.testing.assert_allclose(s["f"], exp_f, rtol=1e-14)
    np.testing.assert_allclose(s["opora"], exp_o, rtol=1e-14)
    assert list(s["repl"]) == [False, True, True, False, False, True]  # ŷ версии = ŷ опоры
    assert list(s["step"]) == [2019, 2019, 2020, 2025, 2019, 2025]
    assert s["rv"].tolist() == [0.02, 0.04, 0.0, 0.03, 0.01, 0.05] and s["tp"].iloc[3] == D("2026-01-06")  # цель конца декабря — из панели
    L = R.make_losses(s)
    assert list(L.columns) == R.SERIES_COLS + R.LOSS_EXTRA
    loss = [math.nan if rv <= 0 else (rv / f) - math.log(rv / f) - 1 for rv, f in zip(s["rv"], exp_f)]
    assert np.isnan(L["loss"].iloc[2]) and len(L) == 6, "rv = 0: потеря пуста, строка остаётся"
    np.testing.assert_allclose(L["loss"], loss, rtol=1e-13)
    assert list(L["v_m17"]) == [True, True, False, True, True, True]  # год даты прогноза; строки конца декабря 2025 входят (цель известна), rv = 0 — нет
    assert list(L["tp_le_2025"]) == [True, True, True, False, True, False]
    assert list(L["god"]) == [2019, 2019, 2020, 2025, 2019, 2025]
    a = np.mean([np.mean([loss[0], loss[1], loss[3]]), np.mean([loss[4], loss[5]])])
    b = np.mean([np.mean([loss[0], loss[1]]), loss[4]])
    assert abs(R.m17(L, "A") - a) < 1e-13 and abs(R.m17(L, "B") - b) < 1e-13
    t = R.year_slice(L, 2019, "test2019")
    assert len(t) == 3 and set(t["rol"]) == {"test2019"} and set(t["god"]) == {2019}
    assert abs(R.m17(t) - np.mean([np.mean(loss[:2]), loss[4]])) < 1e-13


@pytest.mark.parametrize("form", ["T2a", "exp", "T2v"])
def test_known_answer(form):
    contract(form)


def test_loss_formula_known_value():
    np.testing.assert_allclose(R.qlike([0.02], [0.01]), [1.0 - math.log(2.0)], rtol=1e-15)  # r = 2
    assert R.qlike([1.0], [1.0])[0] == 0.0
    assert np.isnan(R.qlike([0.0, -1.0, np.nan, 1.0], [1.0, 1.0, 1.0, 0.0])).all()


def test_forms_agree_with_package_and_eps():
    assert R.EPS == consts.EPS
    rows = cells(4)
    lib = ocenka.form_frames(rows)
    names = [f for f in lib if f in R.SHIFT]
    assert {"exp", "T2a", "T2b"} <= set(names)
    for name in names:
        assert (lib[name]["f"].to_numpy() == R.apply_form(rows, name)).all(), name
    low = rows.assign(yhat=-60.0)
    assert (R.apply_form(low, "exp") == consts.EPS).all()
    with pytest.raises(KeyError):
        R.apply_form(rows, "T9z")


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        R.make_series(cells(4), cells(5).iloc[1:], "exp", TP_RV)  # ключи различаются
    dup = pd.concat([cells(4), cells(4).iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError):
        R.make_series(dup, dup, "exp", TP_RV)
    keep = R.fill_targets(cells(4), TP_RV)  # заданные цели не меняются
    assert keep["rv"].iloc[:3].tolist() == [0.02, 0.04, 0.0]


def test_d_series_sum_is_m17_difference():
    """17 бумаг с разным числом строк: сумма d_t = М17(b) − М17(a) на общих строках; вес 1 / (17 · n)."""
    rng = np.random.default_rng(7)
    rows = [(f"T{i:02d}", D("2019-01-01") + pd.Timedelta(days=j)) for i in range(17) for j in range(2 + i % 3)]
    mk = lambda: pd.DataFrame(rows, columns=["ticker", "date"]).assign(loss=rng.uniform(0.1, 1.0, len(rows)), v_m17=True)  # noqa: E731
    a, b = mk(), mk()
    b.loc[b.index[3], "v_m17"] = False  # не общая строка
    exp = np.mean([(g_b["loss"].mean() - g_a["loss"].mean()) for (_, g_a), (_, g_b) in zip(a.drop(a.index[3]).groupby("ticker"), b.drop(b.index[3]).groupby("ticker"))])
    d = R.d_series(a, b)
    assert abs(d.sum() - exp) < 1e-13
    ma, mb = R.m17_common(a, b)
    assert abs((mb - ma) - exp) < 1e-13


def test_mutant_loss_not_empty_at_rv_le_0(monkeypatch):
    def bad(rv, f):  # rv ≤ 0 заменён малым положительным: потеря не пуста
        rv, f = np.maximum(np.asarray(rv, dtype=float), 1e-12), np.asarray(f, dtype=float)
        r = rv / f
        return r - np.log(r) - 1.0
    monkeypatch.setattr(R, "qlike", bad)
    with pytest.raises(AssertionError):
        contract()


def test_mutant_v_m17_by_target_year(monkeypatch):
    good = R.make_losses

    def bad(series, years=R.YEARS_FULL, rol=None):
        d = good(series, years, rol)
        d["v_m17"] = d["tp"].dt.year.isin(list(years)).to_numpy() & (d["rv"] > 0).to_numpy()  # год цели: строки конца декабря 2025 выпали
        return d
    monkeypatch.setattr(R, "make_losses", bad)
    with pytest.raises(AssertionError):
        contract()


def test_mutant_form_not_applied(monkeypatch):
    def bad(rows, form, eps=R.EPS):  # f = exp ln-прогноза без поправки
        return np.clip(np.exp(rows["yhat"].to_numpy(dtype=float)), eps, None)
    monkeypatch.setattr(R, "apply_form", bad)
    with pytest.raises(AssertionError):
        contract("T2a")
    with pytest.raises(AssertionError):
        contract("T2v")
