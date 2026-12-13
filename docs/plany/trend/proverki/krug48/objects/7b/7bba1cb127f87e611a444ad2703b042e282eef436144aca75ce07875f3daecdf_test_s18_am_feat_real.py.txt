"""AM-FEAT на реальных 3124 сессиях (S_AM_SPEC разд. 2, 3, 8, 10; AM_AUDIT разд. 1.2, 3.3; гейты F.G1, F.G2; мутации AM-M3, AM-M9 на реальном ряду).
Вложение: S-AMT = `CM/feat.parquet` ≤ 1e-13, S-AM при a ≡ 1 = S-AMT побитно, S-AMP при сдвиге 0 = S-AM побитно; окна против независимого
эталона; 34 даты D_M с усечённым окном 22. Тесты только читают (`data/` не пишут)."""
import numpy as np
import pandas as pd
import pytest

import s18_am_feat_helpers as H
from models_v2.s18 import am_data as AD
from models_v2.s18 import cm_feat as CF

CORE = ["c_w", "c_m", "p_w", "p_m", "u_m", "sc", "sp", "su", "Hc", "Hp"]
TRUNC_DATES = pd.date_range("2022-04-29", "2022-06-22", freq="B")


@pytest.fixture(scope="module")
def act():
    return AD.activity()


@pytest.fixture(scope="module")
def amt():
    return H.mod().build("AMT")


@pytest.fixture(scope="module")
def am(act):
    return H.mod().build("AM")


@pytest.fixture(scope="module")
def feat():
    return pd.read_parquet(CF.FEAT_PATH)


@pytest.fixture(scope="module")
def dm():
    return CF.dm_dates()


def test_columns_index_and_passthrough_cols(am, amt, feat):
    cols = CF.BASE + ["rv", "seg", "j", "span5", "span22", "trunc22"]
    for f in (am, amt):
        assert list(f.columns) == cols and len(f) == 3124
        assert f.index.equals(feat.index)
        for k in ("rv", "seg", "j", "c", "p", "u"):
            assert np.array_equal(f[k].to_numpy(float), feat[k].to_numpy(float), equal_nan=True), k


def test_amt_equals_feat_parquet_1e13_and_same_nan_mask_am_m3(amt, feat):
    for k in CORE:
        a, b = amt[k].to_numpy(float), feat[k].to_numpy(float)
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), k
        m = np.isfinite(b)
        assert m.sum() > 2000, k
        assert (np.abs(a[m] - b[m]) <= 1e-13 * np.abs(b[m])).all(), k  # u = 0 на части сессий: сравнение без деления


def test_am_at_a_equal_one_is_amt_bitwise_through_activity(act, amt, monkeypatch):
    """Подмена часов активности на единицы (a_clock ≡ 1): боевой путь `build("AM")` обязан дать ровно S-AMT."""
    ones = act.assign(a_clock=1.0)
    monkeypatch.setattr(AD, "activity", lambda *a, **k: ones)
    pd.testing.assert_frame_equal(H.mod().build("AM"), amt, check_exact=True)


def test_amp_at_zero_shift_is_am_bitwise(act, am, monkeypatch):
    sh = act.assign(a_shift=act["a_clock"])
    monkeypatch.setattr(AD, "activity", lambda *a, **k: sh)
    pd.testing.assert_frame_equal(H.mod().build("AMP"), am, check_exact=True)


def test_hours_by_kind(act):
    m = H.mod()
    assert np.array_equal(m.hours("AMT", act), np.ones(len(act)))
    assert np.array_equal(m.hours("AM", act), act["a_clock"].to_numpy(float))
    assert np.array_equal(m.hours("AMP", act), act["a_shift"].to_numpy(float))


def test_am_differs_from_amt_only_after_r0_positive_control(am, amt, act):
    i0 = int(act.index.get_loc(AD.R0))
    for k in ("c_w", "c_m", "p_m", "sc", "Hc"):
        a, b = am[k].to_numpy(float), amt[k].to_numpy(float)
        h = np.isfinite(b[:i0])  # до r0 часы календарные — те же числа (порядок суммирования с другой длиной окна — шум ≤ 1e-13)
        assert np.array_equal(np.isfinite(a[:i0]), h), k
        assert (np.abs(a[:i0][h] - b[:i0][h]) <= 1e-13 * np.abs(b[:i0][h])).all(), k
        m =np.isfinite(a[i0:]) & np.isfinite(b[i0:])
        scale = np.maximum(np.abs(b[i0:][m]), 1e-300)
        assert np.max(np.abs(a[i0:][m] - b[i0:][m]) / scale) > 1e-3, k  # после r0 часы реально меняют окно


def test_windows_equal_independent_reference_on_real_series(am, act):
    k = CF.components(CF.load_c())
    seg = am["seg"].to_numpy()
    a = act["a_clock"].to_numpy(float)
    for name in "cp":
        for L, col in ((5, name + "_w"), (22, name + "_m")):
            rX, _, _, _ = H.ref(k[name], a, seg, L)
            got = am[col].to_numpy(float)
            m = np.isfinite(rX)
            assert np.array_equal(np.isfinite(got), m), col
            assert np.max(np.abs(got[m] / rX[m] - 1.0)) <= 1e-12, col
    rX, rsp, _, _ = H.ref(k["c"], a, seg, 22)
    m = np.isfinite(rX)
    assert np.array_equal(am["span22"].to_numpy()[m], rsp[m])
    _, rsp5, _, _ = H.ref(k["c"], a, seg, 5)
    m5 = np.isfinite(am["c_w"].to_numpy(float))
    assert np.array_equal(am["span5"].to_numpy()[m5], rsp5[m5])


def test_trunc22_flag_equals_reference_touch_semantics_on_real_series(am, act):
    k = CF.components(CF.load_c())
    _, _, rtr, _ = H.ref(k["c"], act["a_clock"].to_numpy(float), am["seg"].to_numpy(), 22)
    m = np.isfinite(am["c_m"].to_numpy(float))
    got = am["trunc22"].to_numpy()[m].astype(bool)
    assert np.array_equal(got, rtr[m]), list(am.index[m][got != rtr[m]][:5])


def test_34_dates_where_window_22_touches_segment_start_on_dm(am, dm):
    """AM_AUDIT 3.2 / S_AM_SPEC разд. 3: на D_M у 34 дат (2022-04-29…2022-06-22) окно 22 единиц упирается в начало сегмента 2022: строка начала
    сегмента входит с весом > 0, то есть span22 = число строк сегмента до d. Критерий считается здесь независимо от колонки trunc22."""
    seg = am["seg"].to_numpy()
    rows = pd.Series(seg).groupby(seg).cumcount().to_numpy() + 1  # номер строки внутри сегмента
    touch = pd.Series((am["span22"].to_numpy() == rows) & np.isfinite(am["c_m"].to_numpy(float)), index=am.index)
    got = touch.loc[dm][touch.loc[dm]].index
    assert len(got) == 34, (len(got), list(got[:3]), list(got[-3:]))
    assert got[0] == pd.Timestamp("2022-04-29") and got[-1] == pd.Timestamp("2022-06-22")
    assert (am.loc[got, "seg"] == 1).all()
    strict = am.loc[dm, "trunc22"].to_numpy(bool)
    assert set(am.loc[dm].index[strict]) <= set(got)  # строго усечённые ⊆ упирающихся


def test_window_5_not_touching_and_median_span22_24_on_dm(am, dm, act):
    k = CF.components(CF.load_c())
    _, _, tr5, touch5 = H.ref(k["c"], act["a_clock"].to_numpy(float), am["seg"].to_numpy(), 5)
    assert not (tr5 | touch5)[am.index.isin(dm)].any()  # у окна 5 усечений на D_M нет
    assert am.loc[dm, "span22"].median() == 24.0  # AM_AUDIT 3.2: медиана 24 сессии
    assert am.loc[dm, "span5"].median() == 6.0


def test_dm_dates_are_all_finite_in_core_columns(am, dm):
    t = am.loc[dm, CORE + ["span5", "span22"]]
    assert np.isfinite(t.to_numpy(float)).all()
    assert (am.loc[dm, "span5"] >= 2).all() and (am.loc[dm, "span22"] >= 6).all()  # при a ≤ 4 окно 22 — не меньше 6 сессий
