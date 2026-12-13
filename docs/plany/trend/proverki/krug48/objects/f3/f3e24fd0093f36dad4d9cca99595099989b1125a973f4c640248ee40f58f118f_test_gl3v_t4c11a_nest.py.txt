"""Р7-K11A, K11A-1/3: вложения рядов цикла 11А (`ser11a`) — выключенные расширения дают прежние ряды побитно; мутанты A-M7, A-M8, A-M9, A-M16. Синтетика (малая сетка деревьев) + одно реальное вложение HGd = HG на dev (чтение замороженных входов)."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4c10 import form10 as F, walk10 as WK
from models_v2.gl3v.t4c11a import kadr11a as K, ser11a as SE, walk11a as W11
from tests.test_gl3v_t4c11a_helpers import mutant, synth_frame

SER = "models_v2.gl3v.t4c11a.ser11a"


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(W11, "TREES", (10, 20))


@pytest.fixture(scope="module")
def fr():
    return synth_frame(nt=5)


def bits(a):
    return np.ascontiguousarray(a, float).view(np.int64)


def year(fr, Y):
    return (fr["d"] >= np.datetime64(f"{Y}-01-01")) & (fr["d"] < np.datetime64(f"{Y + 1}-01-01"))


def test_first_year_has_no_pool_so_every_series_equals_its_base_bitwise(fr):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(W11, "TREES", (10, 20))
        ser, sn = SE.h1_series(fr)
    k = year(fr, 2017)
    assert not sn["HGN"][0]["active"] and sn["HGN"][0]["point"] == 0
    for nm in ("HGN", "HGNp", "HGt", "HGtm", "HGtS"):
        assert np.array_equal(bits(ser[nm][k]), bits(fr["hh"][k])), nm              # n = 0 ⇒ ln F = ln HH½ побитно
    assert np.array_equal(bits(ser["INL"][k]), bits(fr["lin"][k]))                  # θ = 0 ⇒ ln INL = ln LIN побитно
    assert np.abs(ser["A3"][k] - fr["hh"][k]).max() <= 1e-12                        # θ = 0 ⇒ A3 = HH½ (тождество кадра)
    assert np.array_equal(bits(ser["A3N"][k]), bits(ser["A3"][k]))                  # n = 0 ⇒ A3N = A3 побитно
    assert np.array_equal(bits(ser["A3Np"][k]), bits(ser["A3p"][k]))


def test_off_points_give_base_bitwise_in_every_year(fr):
    ser, sn = SE.h1_series(fr)
    for nm, base in (("HGN", "HH"), ("HGt", "HH"), ("HGtm", "HH"), ("HGtS", "HH"), ("A3N", "A3"), ("INL", "LIN")):
        for s in sn[nm] if nm in sn else []:
            if s["point"] == 0:
                k = year(fr, s["year"])
                assert np.array_equal(bits(ser[nm][k]), bits(ser[base][k])), (nm, s["year"])


def test_series_selection_by_want_is_identical_to_full_run(fr):
    full, _ = SE.h1_series(fr)
    part, _ = SE.h1_series(fr, want=("A3N",))
    assert np.array_equal(bits(full["A3N"]), bits(part["A3N"])) and "HGN" not in part and {"INL", "A3"} <= set(part)


def test_placebo_differs_from_real_when_signal_exists(fr):
    ser, _ = SE.h1_series(fr, want=("HGN", "HGNp"))
    assert not np.array_equal(ser["HGN"], ser["HGNp"])


def test_mutation_am8_zero_of_a3_on_kernel_instead_of_lin_caught(fr):            # A-M8
    m = mutant(SER, 'fr["lin"], X23, 1, "lin"', 'fr["lk"], X23, 1, "lin"')
    ser, _ = m.h1_series(fr, want=("INL",))
    assert not np.array_equal(bits(ser["INL"][year(fr, 2017)]), bits(fr["lin"][year(fr, 2017)]))


def test_mutation_am9_pool_weight_not_half_caught(fr):                           # A-M9
    m = mutant(SER, '0.5 * (fr["b0c8"] + ser["INL"])', '0.6 * fr["b0c8"] + 0.4 * ser["INL"]')
    ser, _ = m.h1_series(fr, want=("A3",))
    assert np.abs(ser["A3"][year(fr, 2017)] - fr["hh"][year(fr, 2017)]).max() > 1e-6


def test_mutation_placebo_with_np_roll_caught(fr):                               # A-M12 (вторая сторона): плацебо не должно содержать значений с конца ряда
    ok = SE.shift_cols(fr, fr["X"])
    assert np.isnan(ok[:252]).all()
    m = mutant(SER, "SHIFT = 252", "SHIFT = 251")
    assert not np.array_equal(np.nan_to_num(m.shift_cols(fr, fr["X"])), np.nan_to_num(ok))


def inl_future_independent(fr):
    """A-M11: данные после 1.1.2019 (y и признаки) не меняют INL года 2018 и ранее (стандартизация и подгонка LIN — по закрытому пулу)."""
    base, _ = SE.h1_series(fr, want=("INL",))
    t = dict(fr, y=fr["y"].copy(), X=fr["X"].copy())
    f = fr["d"] >= np.datetime64("2019-01-01")
    t["y"][f] *= 3.0
    t["X"][f] = -t["X"][f] * 2.0
    new, _ = SE.h1_series(t, want=("INL",))
    k = fr["d"] < np.datetime64("2018-12-28")
    return bool(np.array_equal(bits(base["INL"][k]), bits(new["INL"][k])))


def test_lin_standardization_uses_closed_pool_only_am11(fr, monkeypatch):
    assert inl_future_independent(fr)

    def pred_lin_whole_sample(X, tk, off, y, T, lams):                           # мутант: μ, σ стандартизации по всей выборке, а не по пулу T
        Z = F.std_apply(X, tk, F.std_fit(X, tk))
        w = F.weights(tk[T])
        return {lam: off + F.lin_g(Z, F.lin_fit(Z[T], off[T], y[T], w, lam)) for lam in lams}

    monkeypatch.setattr(WK, "_pred_lin", pred_lin_whole_sample)
    assert not inl_future_independent(fr)


# ---- реальные данные: вложение карточки (2) и граница окна (A-M16) ----
@pytest.fixture(scope="module")
def real():
    return K.frame("dev")


def test_real_nesting_hgd_equals_hg_bitwise_and_dev_window(real):
    fr = real
    assert fr["key"]["date"].max() <= np.datetime64("2021-12-31") and fr["key"]["tp"].max() <= np.datetime64("2021-12-31")      # A-M16: строк t⁺ > 2021-12-31 нет
    assert float(np.abs(fr["hh"] - 0.5 * (fr["b0c8"] + fr["lin"])).max()) <= 1e-12
    ix = [fr["cols"].index(c) for c in SE.FE.HG_COLS]
    a, _ = W11.walk_gbm(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["hh"], fr["X"][:, ix], 1, SE.years_of(fr), F.TREES, False, False)
    assert np.array_equal(bits(a), bits(fr["hg"]))                                # HGd = HG (ряд единицы C10) побитно
    b, _ = WK.walk_g(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["hh"], fr["X"][:, ix], 1, "gbm", SE.years_of(fr))
    assert np.array_equal(bits(b), bits(a))


def test_mutation_am16_row_after_window_caught(real, monkeypatch):
    base = dict(real)
    base["b0"] = base.pop("hh")                                                   # вход кадра C10 (до переименования в kadr11a)
    key = base["key"].copy()
    key.loc[key.index[-1], "tp"] = np.datetime64("2022-01-04")
    monkeypatch.setattr(K.K, "frame", lambda h, scope: {**base, "key": key})
    with pytest.raises(K.SpecMismatch):
        K.frame("dev")
