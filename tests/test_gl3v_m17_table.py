"""М17 (Р1-A): `m17_table` — строгий `align` для ряда, пары на общих ключах, строка сводки; мутанты таблицы."""
from __future__ import annotations

import math

import pandas as pd
import pytest

import gl3v_m17_helpers as H

TOL = 1e-12
EV = H.real("evalq")
Y2 = (2019, 2020)


@pytest.fixture(autouse=True)
def clean_mutants():
    yield
    H.drop_mutants()


def T():
    return H.real("m17_table")


def _loss(r):
    return r - math.log(r) - 1


def _truth(frames_ratio, keep=lambda k, yi, j: True, years=Y2):
    """Q по бумагам и M17: потеря строки — среднее потерь по `frames_ratio` (список функций (k, yi, j) -> r); независимо на math."""
    Q = {}
    for k in range(17):
        v = [math.fsum(_loss(f(k, yi, j)) for f in frames_ratio) / len(frames_ratio)
             for yi in range(len(years)) for j in range(H.n_of(k, yi)) if keep(k, yi, j)]
        if v:
            Q[H.tk(k)] = math.fsum(v) / len(v)
    return Q


def _r(shift):
    return lambda k, yi, j: H.ratio(k, yi, j) * shift


# ---- _own_L: строгое выравнивание, среднее по зёрнам ----
def test_own_L_mean_of_seed_losses_known_answer():
    fr = [H.align_frame(shift=s) for s in (1.0, 1.1, 0.9)]
    L = T()._own_L(fr)
    Q = _truth([_r(1.0), _r(1.1), _r(0.9)])
    got = H.real("m17").per_ticker(L, ["a"], Y2)["a"]
    assert len(got) == 17 and all(abs(got[t] - q) < TOL for t, q in Q.items())
    assert set(L.columns) == {"date", "ticker", "rv", "year", "a"}


def test_own_L_strict_align_refuses_different_keys_and_facts():
    f = H.align_frame()
    with pytest.raises(EV.KeyMismatch):  # у второго зерна нет одной строки
        T()._own_L([f, f.iloc[1:].copy()])
    g = f.copy()
    g.loc[0, "rv"] = 2.5  # другой факт на тех же ключах
    with pytest.raises(EV.KeyMismatch):
        T()._own_L([f, g])
    with pytest.raises(EV.KeyMismatch):  # дубль ключа
        T()._own_L([f, pd.concat([f, f.iloc[:1]], ignore_index=True)])


INTERSECT = ('    L = evalq.align(dict(zip(names, frames)))\n',
             '    ix = [d.set_index(["date", "ticker"]).index for d in frames]\n'
             '    com = ix[0]\n'
             '    for i in ix[1:]:\n'
             '        com = com.intersection(i)\n'
             '    frames = [d[i.isin(com)] for d, i in zip(frames, ix)]\n'
             '    L = evalq.align(dict(zip(names, frames)))\n')


def _strict(mod):
    f = H.align_frame()
    try:
        mod._own_L([f, f.iloc[1:].copy()])
    except EV.KeyMismatch:
        return
    raise AssertionError("_own_L молча свёл ряды с разными ключами к пересечению")


def test_strict_check_passes_on_original_and_mutant_intersection_is_caught():
    _strict(T())
    with pytest.raises(AssertionError, match="пересечению"):
        _strict(H.mutant("m17_table", INTERSECT, tag="intersection"))


# ---- _pair_L / _pair_stats: общие ключи пары через align ----
def _pair_frames():
    fa = H.align_frame(shift=1.0)
    fb = H.align_frame(shift=1.0)
    shifts = {k: (1.3 if k < 6 else (1.0 if k < 9 else 0.8)) for k in range(17)}
    fb["f"] = [f / shifts[int(t[1:])] for f, t in zip(fb["f"], fb["ticker"])]  # r_b = r · shift_k
    return fa, fb, shifts


def _pair_truth(fa_keep=lambda k, yi, j: True):
    _, _, sh = _pair_frames()
    qa = _truth([_r(1.0)], fa_keep)
    qb = {}
    for t in qa:
        k = int(t[1:])
        v = [_loss(H.ratio(k, yi, j) * sh[k]) for yi in range(2) for j in range(H.n_of(k, yi)) if fa_keep(k, yi, j)]
        qb[t] = math.fsum(v) / len(v)
    return qa, qb


def test_pair_L_common_keys_and_known_stats():
    fa, fb, _ = _pair_frames()
    fa = pd.concat([fa, fa.iloc[:3].assign(date=pd.Timestamp("2019-02-01"), ticker="Z00")], ignore_index=True)  # лишние ключи только у модели
    fb2 = fb.iloc[:-1]  # у базы нет последней строки (Z16, 2020)
    L = T()._pair_L([fa], [fb2])
    assert len(L) == len(fb2) and set(L.columns) == {"date", "ticker", "rv", "year", "a", "b"}
    last = (16, 1, H.n_of(16, 1) - 1)
    qa, qb = _pair_truth(lambda k, yi, j: (k, yi, j) != last)
    st = T()._pair_stats(L, Y2)
    assert st["status"] == "ок" and st["n"] == len(fb2)
    assert abs(st["m17_a"] - math.fsum(qa.values()) / 17) < TOL and abs(st["m17_b"] - math.fsum(qb.values()) / 17) < TOL
    impr = sum(1 for t in qa if qb[t] - qa[t] > 1e-9)
    worse = sum(1 for t in qa if qb[t] - qa[t] < -1e-9)
    assert (st["n_impr"], st["n_worse"], st["n_eq"]) == (impr, worse, 17 - impr - worse)
    assert min(impr, worse, 17 - impr - worse) > 0, "на этих данных есть бумаги всех трёх родов"


def test_pair_L_refuses_different_fact_and_excludes_nonpositive_rv_for_both():
    fa, fb, _ = _pair_frames()
    g = fb.copy()
    g.loc[5, "rv"] *= 1.5
    with pytest.raises(EV.KeyMismatch):
        T()._pair_L([fa], [g])
    fb0 = fb.copy()
    fb0.loc[5, "rv"] = 0.0  # rv ≤ 0 у базы — строка исключается и у модели
    assert len(T()._pair_L([fa], [fb0])) == len(fa) - 1


def test_pair_stats_sixteen_tickers_and_missing_year_are_not_silent():
    fa, fb, _ = _pair_frames()
    L16 = T()._pair_L([fa], [fb[fb["ticker"] != "Z05"]])
    st = T()._pair_stats(L16, Y2)
    assert st["status"].startswith("нет сравнения") and "m17_a" not in st
    st = T()._pair_stats(T()._pair_L([fa], [fb]), (2019, 2020, 2021))
    assert st["status"].startswith("нет сравнения: нет строк за годы") and "2021" in st["status"]


def test_pair_stats_noise_between_identical_series_is_equal():
    fa, _, _ = _pair_frames()
    fb = fa.copy()
    fb["f"] = fb["f"] * (1 + 1e-13)  # шум float: потери различаются ~1e-13
    st = T()._pair_stats(T()._pair_L([fa], [fb]), Y2)
    assert (st["n_impr"], st["n_worse"], st["n_eq"]) == (0, 0, 17)


def test_mutant_tolerance_zero_is_caught_by_noise_test():
    m = H.mutant("m17_table", ("tol=TOL_EQ", "tol=0.0"), tag="tol0")
    fa, _, _ = _pair_frames()
    fb = fa.copy()
    fb["f"] = fb["f"] * (1 + 1e-13)
    st = m._pair_stats(m._pair_L([fa], [fb]), Y2)
    assert (st["n_impr"], st["n_worse"], st["n_eq"]) != (0, 0, 17), "мутант с tol = 0 обязан отличаться на шуме 1e-13"


# ---- _row: столбец М17 — это М17, не D1 ----
def _ser(key="t1_k0"):
    return T().Ser(key, "Ряд", "HAR", ("dev",), None)


def test_row_m17_column_is_m17_not_d1():
    rs = H.rows(years=H.YEARS5)
    ex = H.exact(rs, H.YEARS5)
    r = T()._row(_ser(), 1, "dev", H.frame(rs), None, {})
    assert r["status"] == "ок" and r["n_tickers"] == 17 and r["n_rows"] == len(rs)
    assert abs(r["M17"] - float(ex["M"])) < TOL and abs(r["D1"] - float(ex["D1"])) < TOL and abs(r["D2"] - float(ex["D2"])) < TOL
    assert min(abs(r["M17"] - r["D1"]), abs(r["M17"] - r["D2"])) > 1e-3 and abs(r["D1"] - r["D2"]) > 1e-4
    assert r["K0_status"] == "—" and r["own_status"] == "—"  # ряд сам себе К0, печатного нет


def test_row_sixteen_tickers_refuses_and_missing_year_or_error_is_no_series():
    with pytest.raises(H.real("m17").M17Refusal):
        T()._row(_ser(), 1, "dev", H.frame(H.rows(skip=(3,), years=H.YEARS5)), None, {})
    miss = H.frame(H.rows(years=H.YEARS5[:-1]))
    r = T()._row(_ser(), 1, "dev", miss, None, {})
    assert r["status"].startswith("нет ряда: нет строк за годы") and "M17" not in r
    r = T()._row(_ser(), 1, "dev", None, "нет файла x", {})
    assert r["status"] == "нет ряда: нет файла x" and "M17" not in r


def test_mutant_d1_in_m17_column_is_caught():
    m = H.mutant("m17_table", ('"M17": r["m17"],', '"M17": float(evalq.d1(L, ["a"], years)["a"]),'), tag="d1_in_m17")
    rs = H.rows(years=H.YEARS5)
    r = m._row(m.Ser("t1_k0", "Ряд", "HAR", ("dev",), None), 1, "dev", H.frame(rs), None, {})
    assert abs(r["M17"] - float(H.exact(rs, H.YEARS5)["M"])) > 1e-3, "мутант подменил М17 на D1 — тест известного ответа его ловит"
