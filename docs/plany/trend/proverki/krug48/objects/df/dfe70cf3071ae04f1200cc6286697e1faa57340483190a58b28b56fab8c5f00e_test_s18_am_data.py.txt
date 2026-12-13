"""AM-DATA (S_AM_SPEC разд. 3, 10; AM_AUDIT разд. 1.2, 3.1–3.3; гейт D.G1): числа аудита, известные ответы на синтетике,
эталон из сырых баров, AST «RV не читается». Мутации AM-M2 (норма), AM-M4 (сдвиг), AM-M11 (q) — сверкой с эталоном."""
import ast
import importlib.util

import numpy as np
import pandas as pd
import pytest

import test_s18_am_data_h as H


@pytest.fixture(scope="module")
def act():
    return H.mod().activity()


@pytest.fixture(scope="module")
def ref(act):
    return H.oracle(H.turnover(H.raw_bars()))


def test_constants_are_declared_before_count():
    m = H.mod()
    assert (m.NORM, m.LO, m.HI, m.SHIFT) == (250, 0.25, 4.0, 252)
    assert pd.Timestamp(m.R0) == pd.Timestamp("2016-06-03")


def test_3124_sessions_columns_and_calendar_index(act):
    assert len(act) == 3124
    assert pd.DatetimeIndex(act.index).equals(H.calendar())
    for c in ("v", "n_bars", "u1", "a_raw", "a", "a_clock", "a_shift", "q22", "seg"):
        assert c in act.columns, c


def test_turnover_positive_and_units_screen_u1_zero_days(act):
    assert (act["v"] > 0).all()
    u1 = act["u1"].to_numpy(float)
    assert np.isfinite(u1).all()
    assert ((u1 >= 0.9) & (u1 <= 1.1)).all()
    assert 0.9990 < u1.min() and u1.max() < 1.0013  # 0,99928…1,00118 (AM_AUDIT 3.2)


def test_audit_numbers_mean_clip_counts_r0(act):
    a = act["a"].dropna()
    assert len(a) == 2874
    assert abs(a.mean() - 0.995) < 5e-4
    raw = act["a_raw"].dropna()
    assert int((raw < 0.25).sum()) == 65 and int((raw > 4.0).sum()) == 18
    low22 = raw[(raw < 0.25) & (raw.index.year == 2022)]
    assert len(low22) == 41
    assert a.min() == 0.25 and a.max() == 4.0
    assert act["a"].first_valid_index() == pd.Timestamp("2015-06-03")


def test_audit_mean_a_by_year(act):
    a = act["a"].dropna()
    m = a.groupby(a.index.year).mean()
    for y, want in {2018: 1.26, 2019: 0.83, 2020: 1.28, 2022: 0.78, 2025: 0.82}.items():
        assert abs(m[y] - want) < 0.006, (y, m[y])


def test_r0_clock_is_calendar_before_r0_and_a_after(act):
    r0 = pd.Timestamp(H.mod().R0)
    before, after = act.index < r0, act.index >= r0
    assert before.sum() == 502
    assert (act.loc[before, "a_clock"] == 1.0).all()
    assert (act.loc[before, "a_shift"] == 1.0).all()
    assert np.array_equal(act.loc[after, "a_clock"].to_numpy(), act.loc[after, "a"].to_numpy())


def test_matches_independent_oracle_from_raw_bars(act, ref):
    for c in ("a_raw", "a", "a_clock", "a_shift"):
        np.testing.assert_allclose(act[c].to_numpy(float), ref[c].to_numpy(), rtol=1e-12, atol=0, equal_nan=True, err_msg=c)
    np.testing.assert_allclose(act["v"].to_numpy(float), H.turnover(H.raw_bars()).to_numpy(), rtol=1e-12)


def test_norm_excludes_own_session_and_uses_only_past_250(act):
    """AM-M2: N_r — 250 предыдущих сессий. Если бы сессия r входила в норму, a_raw был бы равен v/((Σ+v)/250)."""
    v = act["v"].to_numpy(float)
    for i in (250, 777, 2500):
        n_past = v[i - 250:i].mean()
        assert act["a_raw"].iloc[i] == pytest.approx(v[i] / n_past, rel=1e-12)
        n_with = v[i - 249:i + 1].mean()
        assert abs(act["a_raw"].iloc[i] - v[i] / n_with) > 1e-6  # норма с днём r дала бы другое число


def test_q22_is_log_mean_of_clock_window_inside_segment(act):
    seg = act["seg"].to_numpy()
    want = H.q_oracle(act["a_clock"].to_numpy(float), seg)
    ok = np.isfinite(want)
    assert ok.sum() > 3000
    np.testing.assert_allclose(act["q22"].to_numpy(float)[ok], want[ok], rtol=1e-12, atol=1e-14)
    assert (act["q22"].iloc[:400].to_numpy(float)[22:400] == 0.0).all()  # до r0 часы календарные, ln 1 = 0


def test_segments_two_split_at_halt_2022(act):
    s = act["seg"]
    assert s.nunique() == 2
    before, after = s[s.index < "2022-02-28"], s[s.index > "2022-03-24"]
    assert before.nunique() == 1 and after.nunique() == 1 and before.iloc[0] != after.iloc[0]
    assert len(s[(s.index >= "2022-02-28") & (s.index <= "2022-03-24")]) == 0  # в остановке канонических сессий нет


def test_synthetic_constant_turnover_gives_all_ones():
    cal = H.calendar()
    b = H.scaled(H.raw_bars(), pd.Series(3.0e9, index=cal))
    a = H.activity(b)
    np.testing.assert_allclose(a["a_raw"].dropna().to_numpy(), 1.0, rtol=1e-12)
    np.testing.assert_allclose(a["a_shift"].to_numpy(), 1.0, rtol=1e-12)
    np.testing.assert_allclose(a["a_clock"].to_numpy(), 1.0, rtol=1e-12)
    q = a["q22"].to_numpy(float)
    assert int(np.isnan(q).sum()) == 42  # по 21 строке в начале каждого сегмента (окно не целиком в сегменте)
    np.testing.assert_allclose(q[~np.isnan(q)], 0.0, atol=1e-12)


def test_synthetic_spike_known_answer_norm_clip_shift_without_wraparound():
    """v ≡ 1 кроме сессии 1000 (×10) и 1500 (×0,01). Известные ответы: a_raw, clip, a_shift = a_{r−252} без переноса."""
    cal = H.calendar()
    g = pd.Series(1.0e9, index=cal)
    g.iloc[1000], g.iloc[1500] = 1.0e10, 1.0e7
    a = H.activity(H.scaled(H.raw_bars(), g))
    assert a["a_raw"].iloc[1000] == pytest.approx(10.0, rel=1e-12)
    assert a["a"].iloc[1000] == 4.0
    n_after = (249 + 10.0) / 250
    assert a["a_raw"].iloc[1001] == pytest.approx(1 / n_after, rel=1e-12)
    assert a["a_raw"].iloc[1250] == pytest.approx(1 / n_after, rel=1e-12)
    assert a["a_raw"].iloc[1251] == pytest.approx(1.0, rel=1e-12)  # сессия 1000 вышла из окна нормы
    assert a["a_raw"].iloc[1500] == pytest.approx(0.01, rel=1e-12)  # окно нормы 1250…1499 — все единицы
    assert a["a"].iloc[1500] == 0.25
    assert a["a_shift"].iloc[1000 + 252] == 4.0
    assert a["a_shift"].iloc[1500 + 252] == 0.25
    assert a["a_shift"].iloc[1000] == pytest.approx(1.0)  # a_748 = 1, не a_1000 и не a_{1000+252}
    assert (a["a_shift"].iloc[:502] == 1.0).all()  # np.roll принёс бы сюда хвост ряда
    assert a["a_clock"].iloc[1000] == 4.0 and a["a_clock"].iloc[300] == 1.0


def test_shift_series_is_past_values_exactly(act):
    r0 = 502
    assert np.array_equal(act["a_shift"].to_numpy()[r0:], act["a"].to_numpy()[r0 - 252:len(act) - 252])
    # распределение a_shift на [r0; конец] = распределение a на [r0 − 252; конец − 252]
    assert np.array_equal(np.sort(act["a_shift"].to_numpy()[r0:]), np.sort(act["a"].to_numpy()[r0 - 252:len(act) - 252]))


def test_module_does_not_read_rv_ast():
    """D.G1: нет build_daily, нет столбца rv; источники RV/компонент не импортируются."""
    spec = importlib.util.find_spec("models_v2.s18.am_data") if not H.MUT else None
    path = H.MUT or spec.origin
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "build_daily" not in names
    strs = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert "rv" not in strs and "RV" not in strs
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            txt = ast.unparse(n)
            for bad in ("C_sessions", "cm_feat", "rck", "hp_ctrl", "hv2_dec", "iv_syn"):
                assert bad not in txt, txt
    assert "C_sessions" not in src and "feat.parquet" not in src and "rck.parquet" not in src


def test_no_value_filled_zero_or_nonpositive_turnover_stops():
    """R7: сессия с v = 0 — стоп (без подстановки, Д4)."""
    b = H.raw_bars()
    cal = H.calendar()
    day = b["begin"].dt.normalize()
    bad = b.copy()
    bad.loc[day == cal[1200], "value"] = 0.0
    mp = pytest.MonkeyPatch()
    try:
        H.Patched(mp, bad)
        with pytest.raises((SystemExit, ValueError, AssertionError, RuntimeError)):
            H.mod().activity()
    finally:
        mp.undo()
