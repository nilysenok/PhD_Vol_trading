"""st28: известные ответы рядов опоры g и m. (а) синтетика с известными коэффициентами; (б) движок с границей «дата пары ≤ 31.12.(y−2)» и ранним стартом даёт ряд p1 побитно;
(в) ряд m в январе года y равен ряду g года y побитно; загрузчик с проверкой sha256; ширина таблицы dev и отсутствие лет после 2021; пустая лента."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_k14 as K, st25_ryad as R25, st25_synt as S, st28_engine as E, st28_ryad as R, st28_sverka as SV

PS = S.synthetic_panel()
SAME = ["ticker", "date", "h", "f", "opora", "repl", "yakor", "n_par"]


def test_p1_engine_equals_st25_synthetic_bitwise():
    for h in (1, 5, 22):
        pd.testing.assert_frame_equal(E.build_k(PS, h)[0], K.forecast(PS, h)[0], check_exact=True)


def test_p1_engine_equals_saved_series_real_panel():
    p = R25.load_panel()
    for h in (1, 5, 22):
        pd.testing.assert_frame_equal(E.build_k(p, h)[0], R25.load_opora("p1", h), check_exact=True)


def _jan_equal(g: pd.DataFrame, m: pd.DataFrame) -> int:
    jm = (m["date"].dt.month == 1).to_numpy()
    a, b = g[jm].reset_index(drop=True), m[jm].reset_index(drop=True)
    pd.testing.assert_frame_equal(a[SAME], b[SAME], check_exact=True)
    assert set(a["pravilo"]) <= {"g", "net"} and set(b["pravilo"]) <= {"m", "net"} and ((a["pravilo"] == "net") == (b["pravilo"] == "net")).all()
    return int((a["pravilo"] == "g").sum())


def test_january_of_m_equals_g_synthetic_bitwise():
    for h in (1, 5, 22):
        assert _jan_equal(E.build(PS, "g", h)[0], E.build(PS, "m", h)[0]) > 100  # не пустое сравнение


def test_january_of_m_equals_g_real_panel_bitwise():
    p = R25.load_panel()
    for h in (1, 5, 22):
        assert _jan_equal(E.build(p, "g", h)[0], E.build(p, "m", h)[0]) > 1000


def _lin(X, ok, b, c):
    """X·b + c только на пригодных строках (в строках без окон X мог быть любым — берём строки по маске)."""
    z = np.full(len(X), np.nan)
    z[ok] = X[ok] @ b + c
    return z


def known_coef_panel(seed=3):
    """Панель, где ŷ^λ = X·b + c точно (шума нет): y_h = (X·b + c)^(1/λ) при X ≥ 0, b > 0."""
    p = S.synthetic_panel(tickers=("AAA", "BBB"), seed=seed)
    X, ok = K.design(p)
    rng = np.random.default_rng(seed)
    b, c = rng.uniform(0.05, 0.5, X.shape[1]), 0.02
    z = _lin(X, ok, b, c)
    for h in S.HORIZONS:
        p[f"y{h}"] = z ** (1 / K.LAM)
    return p, b, c


@pytest.mark.parametrize("variant", ["g", "m"])
def test_known_coefficients_and_forecast_recovered_synthetic(variant):
    p, b, c = known_coef_panel()
    X, ok = K.design(p)
    fr, info = E.build(p, variant, 5)
    assert len(info) >= 16  # g: 2 бумаги × 8 якорей (2015–2022); m — по месяцам, больше
    for (d, t), v in info.items():
        np.testing.assert_allclose(v["coef"], list(b) + [c], rtol=1e-6, atol=1e-8)  # коэффициенты якоря равны истинным
    want = K.to_f(_lin(X, ok, b, c))
    sel = np.isfinite(fr["f"].to_numpy()) & ~fr["repl"].to_numpy() & ok
    assert sel.sum() > 0.5 * ok.sum()
    np.testing.assert_allclose(fr["f"].to_numpy()[sel], want[sel], rtol=1e-6)
    assert (fr["pravilo"] == variant).sum() == np.isfinite(fr["f"]).sum()


@pytest.mark.parametrize("variant", ["g", "m"])
def test_threshold_100_pairs_and_empty_tape(variant):
    fr, _ = E.build(PS, variant, 1)
    early = fr[fr["date"] < pd.Timestamp("2014-10-01")]
    assert (early["pravilo"] == "net").all() and early["f"].isna().all()  # меньше 100 пар — опоры нет
    assert (fr.loc[fr["pravilo"] != "net", "n_par"] >= 100).all()
    assert (fr["opora"].dropna() == np.log(fr["f"].dropna())).all()
    e = PS.iloc[:0]
    fe, ie = E.build(e, variant, 1)
    assert len(fe) == 0 and not ie
    tiny = PS[PS["date"] < pd.Timestamp("2014-08-01")].reset_index(drop=True)
    ft, _ = E.build(tiny, variant, 5)
    assert (ft["pravilo"] == "net").all()


def test_api_write_load_and_sha_guard(tmp_path):
    p = S.synthetic_panel(tickers=("AAA",), end="2016-12-30")
    out = []
    for v in R.VARIANTS:
        for h in (1, 5, 22):
            fr, _ = R.build(p, v, h)
            f = R.path(v, h, tmp_path)
            tmp_path.mkdir(exist_ok=True)
            fr.to_parquet(f, index=False)
            R.sha_path(v, h, tmp_path).write_text(f"{R.sha_file(f)}  {f.name}\n")
            out.append((v, h, fr))
    for v, h, fr in out:
        got = R.load_opora(v, h, tmp_path)
        pd.testing.assert_frame_equal(got, fr, check_exact=True)
        assert list(got.columns) == ["ticker", "date", "h", "f", "opora", "repl", "yakor", "pravilo", "n_par"]
    assert R.check_all(p, tmp_path)
    with pytest.raises(ValueError):
        R.load_opora("p1", 1, tmp_path)  # вариант k здесь не выдаётся
    f = R.path("g", 1, tmp_path)
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError):
        R.load_opora("g", 1, tmp_path)
    with pytest.raises(FileNotFoundError):
        R.load_opora("m", 5, tmp_path / "net")


def check_m17_dev(fn) -> None:
    """Известный ответ М17 dev: r = rv / f = 2 → QLIKE = 2 − ln 2 − 1; r = 0,5 → 0,5 + ln 2 − 1 (несимметрично); цель после 2021 и год даты вне 2017–2021 в расчёт не входят."""
    d = pd.date_range("2018-01-01", periods=4)
    tp = list(d + pd.Timedelta(days=5))
    q2, q05 = 2 - np.log(2) - 1, 0.5 + np.log(2) - 1
    assert abs(fn(["A"] * 4, d, [2.0] * 4, [1.0] * 4, tp) - q2) < 1e-12
    assert abs(fn(["A"] * 4, d, [0.5] * 4, [1.0] * 4, tp) - q05) < 1e-12
    assert abs(fn(["A", "A", "B", "B"], d, [2.0, 2.0, 0.5, 0.5], [1.0] * 4, tp) - (q2 + q05) / 2) < 1e-12  # среднее по бумагам
    only = fn(["A"] * 3, ["2021-12-20", "2021-12-23", "2022-01-03"], [2.0, 2.0, 50.0], [1.0] * 3, ["2021-12-27", "2021-12-30", "2022-01-10"])
    assert abs(only - q2) < 1e-12
    assert abs(fn(["A"] * 3, d[:3], [2.0, 0.0, -1.0], [1.0] * 3, tp[:3]) - q2) < 1e-12  # rv ≤ 0 не входит


def test_m17_dev_known_answer_and_sign_mutant():
    check_m17_dev(SV.m17_dev)

    def flipped(ticker, date, rv, f, tp):
        return -SV.m17_dev(ticker, date, rv, f, tp)

    def plus(ticker, date, rv, f, tp):
        return SV.m17_dev(ticker, date, np.asarray(rv, float), np.asarray(f, float), tp) + 2 * np.log(2)

    for bad in (flipped, plus):
        with pytest.raises(AssertionError):
            check_m17_dev(bad)


def test_choose_smaller_mean_ratio_and_tie_goes_to_g():
    assert SV.choose(0.99, 1.0) == "g" and SV.choose(1.0, 0.99) == "m" and SV.choose(0.99, 0.99) == "g"


def test_dev_table_width_and_no_late_years(tmp_path):
    m = {"k": {1: 0.2928, 5: 0.3834, 22: 0.5216}, "g": {1: 0.2895, 5: 0.3778, 22: 0.5203}, "m": {1: 0.2916, 5: 0.3840, 22: 0.5240}}
    SV.write_table(SV.table_rows(m), tmp_path)
    md = (tmp_path / "OPORY_dev.md").read_text().split("\n")
    assert max(len(x) for x in md[4:]) <= 60 and all(len(x) <= 60 for x in md[:3] + [""])
    assert "для деревьев выбрана" in (tmp_path / "OPORY_dev.csv").read_text()
    for yr in range(2022, 2027):
        assert str(yr) not in "\n".join(md[2:]) and str(yr) not in (tmp_path / "OPORY_dev.csv").read_text()
