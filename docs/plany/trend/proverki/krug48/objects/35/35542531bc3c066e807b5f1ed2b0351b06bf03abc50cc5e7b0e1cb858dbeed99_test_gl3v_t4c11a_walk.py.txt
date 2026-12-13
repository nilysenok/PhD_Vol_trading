"""Р7-K11A, K11A-1: проход деревьев `walk11a` — PIT (годовая и помесячная переоценка не видят будущего), эмбарго = h явно, вложение (S выкл., годовая, сетка C10 ⇒ HG побитно), плацебо 252 без переноса;
мутанты A-M5, A-M6, A-M10, A-M12, A-M13. Синтетика (малая сетка деревьев); боевых данных и реестра не касается."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4c10 import form10 as F, walk10 as WK
from models_v2.gl3v.t4c11a import ser11a as SE, walk11a as W11
from models_v2.gl3v.t4c7 import walk as W
from models_v2.gl3v.t4c9 import stupeni as ST
from tests.test_gl3v_t4c11a_helpers import mutant, synth_frame, synth_walk

TR = (10, 20)
YEARS = range(2016, 2021)


def run(s, h=1, trees=TR, S=True, monthly=True, years=YEARS):
    return W11.walk_gbm(s["d"], s["tp"], s["tk"], s["y"], s["off"], s["X"], h, years, trees, S, monthly)


def test_signal_found_and_first_year_is_off_bitwise():
    s = synth_walk()
    eta, sn = run(s)
    assert [x["active"] for x in sn][:2] == [False, True] and any(x["point"] > 0 for x in sn)
    assert W.m17(s["y"], eta, s["tk"]) < W.m17(s["y"], s["off"], s["tk"]) - 0.005
    k = s["d"] < np.datetime64("2017-01-01")
    assert np.array_equal(eta[k], s["off"][k])                                   # год без пула: g ≡ 0, ln F = опора побитно


def test_grid_validation():
    s = synth_walk()
    for bad in ((), (20, 10), (10, 10), (0, 10)):
        with pytest.raises(ValueError):
            run(s, trees=bad)


def test_nesting_s_off_annual_c10_grid_equals_walk10_gbm_bitwise():              # вложение карточки: расширения выключены ⇒ HG
    s = synth_walk()
    a, _ = W11.walk_gbm(s["d"], s["tp"], s["tk"], s["y"], s["off"], s["X"], 1, YEARS, F.TREES, False, False)
    b, _ = WK.walk_g(s["d"], s["tp"], s["tk"], s["y"], s["off"], s["X"], 1, "gbm", YEARS)
    assert np.array_equal(a.view(np.int64), b.view(np.int64))
    c, _ = W11.walk_gbm(s["d"], s["tp"], s["tk"], s["y"], s["off"], s["X"], 1, YEARS, F.TREES, True, False)
    assert not np.array_equal(a, c)                                              # S действительно меняет ряд (иначе вложение пустое)


def test_noise_off_support_gives_base_bitwise():
    s = synth_walk(signal=0.0, seed=9)
    eta, sn = run(s)
    off_years = [x["year"] for x in sn if x["point"] == 0]
    assert off_years
    for y in off_years:
        k = (s["d"] >= np.datetime64(f"{y}-01-01")) & (s["d"] < np.datetime64(f"{y + 1}-01-01"))
        assert np.array_equal(eta[k], s["off"][k])


def alter(s, since, annual_cut):
    t = {k: v.copy() for k, v in s.items()}
    fut = s["d"] >= np.datetime64(since)
    t["y"][fut] *= 3.0
    t["X"][fut] = -t["X"][fut]
    return t


def year_future_independent(s=None):
    """Будущее года Y (даты ≥ 1.1.Y+1) не меняет ряд года Y и ранее (A-M5 «закрыто + 1»)."""
    s = synth_walk() if s is None else s
    base, _ = run(s)
    new, _ = run(alter(s, "2019-01-01", True))
    k = s["d"] < np.datetime64("2018-12-29")
    return bool(np.array_equal(base[k], new[k]))


def month_future_independent(s=None):
    """Данные с середины мая и позже не меняют прогнозы мая до этой даты (помесячный пул закрыт по t⁺ < 1-е число месяца)."""
    s = synth_walk() if s is None else s
    base, _ = run(s)
    new, _ = run(alter(s, "2019-05-15", False))
    k = s["d"] < np.datetime64("2019-05-14")
    return bool(np.array_equal(base[k], new[k]))


def test_pit_year_and_month_honest():
    assert year_future_independent() and month_future_independent()


def test_mutation_am5_closed_plus_one_caught(monkeypatch):                       # A-M5: «закрыто + 1» — пул видит будущее
    orig = W.closed
    monkeypatch.setattr(W, "closed", lambda tp, D: orig(tp, np.datetime64(D, "ns") + np.timedelta64(400, "D")))
    assert not year_future_independent() or not month_future_independent()


def test_mutation_am5_month_pool_by_month_end_caught():                          # помесячный пул до конца месяца вместо 1-го числа
    m = mutant("models_v2.gl3v.t4c11a.walk11a", "Tm = W.closed(tp, M.astype(\"datetime64[D]\").astype(\"datetime64[ns]\"))",
               "Tm = W.closed(tp, (M + 1).astype(\"datetime64[D]\").astype(\"datetime64[ns]\"))")
    s = synth_walk()
    base, _ = m.walk_gbm(s["d"], s["tp"], s["tk"], s["y"], s["off"], s["X"], 1, YEARS, TR, True, True)
    t = alter(s, "2019-05-15", False)
    new, _ = m.walk_gbm(t["d"], t["tp"], t["tk"], t["y"], t["off"], t["X"], 1, YEARS, TR, True, True)
    k = s["d"] < np.datetime64("2019-05-14")
    assert not np.array_equal(base[k], new[k])


def year_blocks_of(s):
    """Выигрыши блоков (G) года 2019 при данных года Y = 2019, искажённых после 1 января: честный выбор точки их не видит."""
    t = {k: v.copy() for k, v in s.items()}
    f = (s["d"] >= np.datetime64("2019-01-01")) & (s["d"] < np.datetime64("2020-01-01"))
    t["y"][f] *= 4.0
    t["X"][f] = np.flip(t["X"][f], axis=0)
    g = lambda r: [(x["point"], x["G"]) for x in r[1] if x["year"] == 2019]  # noqa: E731
    return g(run(s)), g(run(t))


def test_year_point_does_not_depend_on_year_data_am6():                          # A-M6: выбор точки по данным года прогноза
    a, b = year_blocks_of(synth_walk())
    assert a == b


def test_mutation_am6_point_by_forecast_year_data_caught(monkeypatch):
    real_blocks = W.blocks_of

    def blocks_with_year(d, tp, P, spec):
        P2 = np.flatnonzero(tp < d[P].max() + np.timedelta64(366, "D"))          # «пул года» вместе с самим годом прогноза
        return real_blocks(d, tp, P2, spec)

    monkeypatch.setattr(W, "blocks_of", blocks_with_year)
    a, b = year_blocks_of(synth_walk())
    assert a != b


def test_embargo_is_h_explicit_am10(monkeypatch):
    s = synth_walk()
    seen = []
    real = W.blocks_of
    monkeypatch.setattr(W, "blocks_of", lambda d, tp, P, spec: (seen.append(spec.embargo), real(d, tp, P, spec))[1])
    run(s, h=1)
    assert seen and set(seen) == {1}
    seen.clear()
    W11.walk_gbm(s["d"], s["tp"], s["tk"], s["y"], s["off"], s["X"], 5, YEARS, TR, True, True)
    assert seen and set(seen) == {5}


def test_mutation_am10_embargo_not_h_caught():
    m = mutant("models_v2.gl3v.t4c11a.walk11a", "W.RSpec(embargo=h)", "W.RSpec(embargo=1)")
    seen = []
    real = W.blocks_of
    m.W.blocks_of = lambda d, tp, P, spec: (seen.append(spec.embargo), real(d, tp, P, spec))[1]
    s = synth_walk()
    try:
        m.walk_gbm(s["d"], s["tp"], s["tk"], s["y"], s["off"], s["X"], 5, YEARS, TR, True, True)
    finally:
        m.W.blocks_of = real
    assert set(seen) == {1} != {5}                                               # мутант не передаёт h: ловится свойством «эмбарго = h»


def test_placebo_shift_252_no_wrap_and_mutations():                              # A-M12
    fr = synth_frame(nt=3, end="2018-12-28")
    X = fr["X"][:, :2]
    out = SE.shift_cols(fr, fr["X"])
    for t in range(3):
        i = np.flatnonzero(fr["tk"] == t)
        assert np.isnan(out[i[:252]]).all() and np.array_equal(out[i[252:], 0], fr["X"][i[:-252], 0])
    bad = mutant("models_v2.gl3v.t4c11a.ser11a", "SHIFT = 252", "SHIFT = 251")
    o2 = bad.shift_cols(fr, fr["X"])
    assert not np.array_equal(np.nan_to_num(o2), np.nan_to_num(out)) and X is not None

    def roll(x, tk, d, k=252, fill=0.0):
        x = np.asarray(x, float)
        y = x.copy()
        for t in np.unique(tk):
            i = np.flatnonzero(tk == t)
            y[i] = np.roll(x[i], k)
        return y

    m2 = mutant("models_v2.gl3v.t4c11a.ser11a", "ST.shifted(", "roll_(")
    m2.roll_ = roll
    o3 = m2.shift_cols(fr, fr["X"])
    assert not np.isnan(o3).any()                                                # перенос с конца ряда: NaN нет — свойство «первые 252 строки бумаги — NaN» его ловит


def x_only_future_independent(s):
    """A-M13: признаки строк с датой ≥ 3 июня не меняют прогнозы строк до этой даты (прогноз строки d использует признак строки d)."""
    T = W.closed(s["tp"], np.datetime64("2019-01-01"))
    base = W11.preds(s["X"], s["tk"], s["off"], s["y"], T, (20,), True)[20]
    X2 = s["X"].copy()
    X2[s["d"] >= np.datetime64("2019-06-03")] += 5.0
    new = W11.preds(X2, s["tk"], s["off"], s["y"], T, (20,), True)[20]
    k = s["d"] < np.datetime64("2019-06-03")
    return bool(np.array_equal(base[k], new[k])) and not np.array_equal(base, new)


def test_features_of_later_days_do_not_change_earlier_forecasts_am13(monkeypatch):
    s = synth_walk()
    assert x_only_future_independent(s)
    real = F.gbm_g
    monkeypatch.setattr(F, "gbm_g", lambda bst, X, n=None: real(bst, np.roll(X, -20, axis=0), n))       # мутант: прогноз строки d по признаку будущих дней (d+1 … d+20; шире окна, чтобы поймать на малой выборке)
    assert not x_only_future_independent(s)
