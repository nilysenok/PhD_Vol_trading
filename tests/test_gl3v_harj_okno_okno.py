"""HARJ-OKNO, окно оценки на синтетике с известным ответом (панель `tests/s_harj_pod_kit`). (1) Число обучающих пар каждого из семи окон равно независимому подсчёту. (2) Структурный сдвиг (с 01.01.2017 закон B):
окно 1 год обязано точно выучить закон B и выиграть у расширяющегося; на стационарном ряду с шумом — длинное окно выигрывает у короткого. (3) Порог 100 пар: окно 1 год допускается, порог движка 250 — нет, подмена порога снимается.
Мутанты: M1 окно на день длиннее; M2 граница обучения по дате позже на год (дата цели после границы); M3 порог не снят / порог 250; M4 длинное окно вместо короткого."""
from __future__ import annotations

import functools
from unittest import mock

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.harj_okno import ok_raschet as RS, ok_spec as S
from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_spec as P
from tests.s_harj_pod_kit import killed, n_expected, panel

LAM, H = 0.625, 5
JC = ("jump", "jump_lag1", "jump_lag5")


@functools.lru_cache(maxsize=None)
def PAN():
    return panel(LAM, JC, end="2019-12-31")


@functools.lru_cache(maxsize=None)
def PAN_BREAK():
    """Закон A до 31.12.2016, закон B — для пар с датой с 01.01.2017."""
    return panel(LAM, JC, end="2019-12-31", alt=lambda days, tp: pd.DatetimeIndex(days) >= pd.Timestamp("2017-01-01"))


def run(wid: str, p, years=(2018, 2019)) -> tuple:
    c = S.cell_of(wid)
    with mock.patch.object(P, "FULL_YEARS", years):
        return RS.forecast_full(p, c, H), c


def check_pairs(wid: str, years=(2018, 2019)) -> None:
    """n_train каждой (бумага, якорь) равно независимому подсчёту `n_expected`."""
    fr, c = run(wid, PAN(), years)
    n = fr.drop_duplicates(["ticker", "anchor"]).set_index(["ticker", "anchor"])["n_train"]
    assert len(n) == 17 * len(years)
    for (t, a), v in n.items():
        assert v == n_expected(PAN(), c, H, t, pd.Timestamp(a)), f"{wid} {t} {a}: {v}"


def test_pairs_equal_independent_count_for_all_seven_windows():
    for wid in S.IDS:
        check_pairs(wid)
    got = {w: run(w, PAN())[0]["n_train"].max() for w in ("OK.W1", "OK.W2", "OK.RAS")}
    assert got["OK.W1"] < got["OK.W2"] < got["OK.RAS"], got  # окно растёт — пар больше


def test_m1_window_one_day_longer_is_caught():
    real = E.bounds

    def longer(c, d):
        lo, hi = real(c, d)
        return (None if lo is None else lo - pd.Timedelta(days=1)), hi

    with mock.patch.object(E, "bounds", longer):
        assert killed(check_pairs, "OK.W1"), "мутант «окно на день длиннее» не пойман"
    check_pairs("OK.W1")


def test_m2_training_boundary_one_year_later_is_caught():
    """Мутант: верхняя граница обучения — сам якорь (цели обучающих пар не закрыты до D)."""
    real = E.bounds
    with mock.patch.object(E, "bounds", lambda c, d: (real(c, d)[0], d)):
        assert killed(check_pairs, "OK.W1"), "мутант «граница обучения позже» не пойман"


def qlike_2019(fr: pd.DataFrame) -> float:
    d = fr[(pd.to_datetime(fr["date"]).dt.year == 2019) & ~fr["repl"]]  # без замен фильтром: известный ответ — точное попадание модели (как `check_exact` ядра)
    assert len(d) > 3000
    return float(evalq.qlike(d["rv"].to_numpy(), d["f"].to_numpy()).mean())


def check_break_known_answer() -> None:
    """Сдвиг закона с 2017 года: окно 1 год (обучение — 2017, закон B) попадает в факт 2019 точно; расширяющееся (смесь A и B) — нет."""
    short, _ = run("OK.W1", PAN_BREAK(), (2019,))
    long_, _ = run("OK.RAS", PAN_BREAK(), (2019,))
    q1, qr = qlike_2019(short), qlike_2019(long_)
    assert q1 < 1e-9, f"окно 1 год не выучило закон B: {q1:.3e}"
    assert qr > 100 * max(q1, 1e-12) and qr > 1e-6, f"расширяющееся не хуже при сдвиге: {qr:.3e}"


def test_structural_break_short_window_wins():
    check_break_known_answer()


def test_m4_long_window_instead_of_short_is_caught():
    mut = tuple((w, None if w == "OK.W1" else y, lab) for w, y, lab in S.WINDOWS)  # мутант: «1 год» на деле расширяющееся
    with mock.patch.object(S, "WINDOWS", mut):
        assert killed(check_break_known_answer), "мутант «окно не применено» не пойман"
    assert S.cell_of("OK.W1").okno_let == 1.0


def noisy(p: pd.DataFrame) -> pd.DataFrame:
    """Стационарный закон + шум цели (σ = 0,3 в логарифме, seed 5): длинное окно оценивает коэффициенты точнее."""
    q, rng = p.copy(), np.random.default_rng(5)
    for h in S.HORIZONS:
        e = np.exp(0.3 * rng.standard_normal(len(q)))
        q[f"y{h}"], q[f"yc{h}"] = q[f"y{h}"] * e, q[f"yc{h}"] * e
    return q


def test_stationary_series_long_window_wins():
    p = noisy(PAN())
    q = {w: qlike_2019(run(w, p, (2019,))[0]) for w in ("OK.W1", "OK.W15", "OK.RAS")}
    assert q["OK.RAS"] < q["OK.W1"] and q["OK.RAS"] < q["OK.W15"], q


def test_n_min_100_admits_one_year_and_engine_250_refuses():
    c = S.cell_of("OK.W1")
    with mock.patch.object(P, "FULL_YEARS", (2016, 2017)):
        fr = RS.forecast_full(PAN(), c, H)  # якорь 2016: обучение — второе полугодие 2014: меньше 250, не меньше 100 пар
        n = int(fr["n_train"].min())
        assert 100 <= n < 250, n
        with mock.patch.object(P, "N_MIN", 250):  # движок без подмены (мутант M3: порог не снят) — отказ
            try:
                E.forecast(PAN(), c, H, "full")
                raise AssertionError("порог 250 не отверг окно 1 год")
            except D.Inadmissible:
                pass
    assert P.N_MIN == 250


def test_m3_threshold_restored_even_on_failure_and_leak_is_caught():
    c = S.cell_of("OK.W1")
    with mock.patch.object(P, "FULL_YEARS", (2015,)):  # якорь 2015: пар меньше 100 — отказ движка
        try:
            RS.forecast_full(PAN(), c, H)
            raise AssertionError("отказа нет")
        except D.Inadmissible:
            pass
    assert P.N_MIN == 250, "порог не возвращён после исключения"

    def leaky(fn, *args):  # мутант: порог ставится и не снимается
        P.N_MIN = 100
        return fn(*args)

    old = P.N_MIN
    try:
        with mock.patch.object(RS, "guarded", leaky):
            assert killed(lambda: (RS.forecast_full(PAN(), c, H), _assert_restored(old))), "мутант «порог не возвращён» не пойман"
    finally:
        P.N_MIN = old


def _assert_restored(old: int) -> None:
    assert P.N_MIN == old, "порог не возвращён"
