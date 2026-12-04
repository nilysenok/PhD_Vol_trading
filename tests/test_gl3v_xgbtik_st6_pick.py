"""xgbtik st6: чистые функции — общий выбор по якорям 2017…Y (равные веса годов), s²_в (своя бумага, якоря ≤ Y), отбор k признаков; мутанты.

Мутанты (копии пакета; фрагмент не найден — тест падает): среднее по годам взвешено числом строк; s²_в по всем бумагам; в s²_в входит якорь Y+1;
ddof = 0; k на единицу больше.
"""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import st6_pick as P

A, B = (0, 2), (1, 2)


def curves(a1, b1, a2=None, b2=None):
    """Две бумаги: у первой кривая (A, B) = (a1, b1), у второй — (a2, b2) (по умолчанию как у первой)."""
    c = lambda a, b: [[A[0], A[1], a], [B[0], B[1], b]]  # noqa: E731
    return {"T1": c(a1, b1), "T2": c(a2 if a2 is not None else a1, b2 if b2 is not None else b1)}


def per_year():
    # равные веса: A = (2+2+1)/3 = 1.667, B = (1+1+2)/3 = 1.333 → B; по строкам (год 2019 в 100 раз тяжелее) выиграла бы A
    return {2017: {"curves": curves(2.0, 1.0), "n_val": 10}, 2018: {"curves": curves(2.0, 1.0), "n_val": 10},
            2019: {"curves": curves(1.0, 2.0), "n_val": 1000}}


def test_pick_multi_known_answer_equal_weights():
    pt, n, score = P.pick_multi(per_year())
    assert (pt, n) == B and score == pytest.approx((1.0 + 1.0 + 2.0) / 3)


def test_pick_multi_mean_over_tickers_then_years():
    """Внутри года — среднее по бумагам (не минимум и не одна бумага): T1 и T2 расходятся, выигрывает среднее."""
    py = {2017: {"curves": curves(1.0, 2.0, 5.0, 2.5), "n_val": 1}}  # средние: A = 3.0, B = 2.25
    assert P.pick_multi(py)[:2] == B
    py = {2017: {"curves": curves(1.0, 4.0, 5.0, 1.0), "n_val": 1}}  # A = 3.0, B = 2.5; минимум по бумагам дал бы A (1.0)
    assert P.pick_multi(py)[:2] == B


def test_pick_multi_ties_and_errors():
    assert P.pick_multi({2017: {"curves": curves(1.0, 1.0), "n_val": 1}})[:2] == A  # ничья — меньшая точка
    with pytest.raises(ValueError):
        P.pick_multi({})
    with pytest.raises(ValueError):
        P.pick_multi({2017: {"curves": curves(float("nan"), 1.0), "n_val": 1}})
    bad = {"T1": [[0, 2, 1.0]], "T2": [[0, 2, 1.0], [1, 2, 1.0]]}
    with pytest.raises(ValueError):
        P.pick_multi({2017: {"curves": bad, "n_val": 1}})


def resid():
    rng = np.random.default_rng(3)
    return {(t, a): rng.normal(0, 0.3 * (1 + k) * (1 + 0.2 * (a - 2017)), 40) for k, t in enumerate(("T1", "T2")) for a in range(2017, 2021)}


def test_s2_pooled_known_answer():
    r = resid()
    exp = float(np.var(np.concatenate([r[("T1", a)] for a in (2017, 2018, 2019)]), ddof=1))
    assert P.s2_pooled(r, "T1", 2019) == pytest.approx(exp, rel=1e-12)
    assert P.s2_pooled(r, "T1", 2017) == pytest.approx(float(np.var(r[("T1", 2017)], ddof=1)), rel=1e-12)
    with pytest.raises(ValueError):
        P.s2_pooled({k: v for k, v in r.items() if k != ("T1", 2018)}, "T1", 2019)  # дыра в якорях
    with pytest.raises(ValueError):
        P.s2_pooled({("T1", 2017): np.array([0.5])}, "T1", 2017)  # одно наблюдение: дисперсия не определена


S2_MUT = {
    "all_tickers": ("st6_pick.py", "parts.append(np.asarray(resid[(ticker, a)], dtype=float))",
                    "parts.extend(np.asarray(v, dtype=float) for (tk, aa), v in resid.items() if aa == a)"),
    "next_anchor": ("st6_pick.py", "for a in range(first, year + 1):\n        if (ticker, a)", "for a in range(first, year + 2):\n        if (ticker, a)"),
    "ddof0": ("st6_pick.py", "np.var(x, ddof=1)", "np.var(x, ddof=0)"),
}


@pytest.mark.parametrize("name", list(S2_MUT))
def test_s2_mutants_caught(tmp_path, name):
    r = resid()
    exp = float(np.var(np.concatenate([r[("T1", a)] for a in (2017, 2018, 2019)]), ddof=1))
    mod = H.mod(H.mutant(tmp_path, *S2_MUT[name]), "st6_pick")
    try:
        got = mod.s2_pooled(r, "T1", 2019)
    except ValueError:
        return
    assert abs(got - exp) > 1e-6 * exp, name


def test_pick_mutant_weighted_by_rows_caught(tmp_path):
    mod = H.mod(H.mutant(tmp_path, "st6_pick.py", "w = np.ones(len(years))  # равные веса годов",
                         "w = np.array([per_year[y]['n_val'] for y in years], dtype=float)"), "st6_pick")
    assert mod.pick_multi(per_year())[:2] == A and P.pick_multi(per_year())[:2] == B  # мутант выбирает иную точку


COLS = [f"c{i}" for i in range(6)]
GAINS = {"T1": {"c0": 10.0, "c1": 0.0, "c2": 6.0, "c3": 5.0}, "T2": {"c0": 0.0, "c1": 9.0, "c2": 6.0, "c4": 1.0}}
# средние: c0 5.0, c1 4.5, c2 6.0, c3 2.5, c4 0.5, c5 0.0 (нет в моделях — 0)


def test_select_features_known_answer():
    assert P.select_features(GAINS, COLS, 3) == ["c0", "c1", "c2"]  # порядок cols, не рейтинга; сумма по бумагам важна (c1 и c0 из разных бумаг)
    assert P.select_features(GAINS, COLS, 1) == ["c2"]
    assert P.select_features(GAINS, COLS, 6) == COLS
    assert P.select_features({"T1": {}}, COLS, 2) == ["c0", "c1"]  # всё 0: ничья — по порядку cols
    for k in (0, 7):
        with pytest.raises(ValueError):
            P.select_features(GAINS, COLS, k)
    with pytest.raises(ValueError):
        P.select_features({}, COLS, 2)


def test_select_features_mutant_k_plus_one_caught(tmp_path):
    mod = H.mod(H.mutant(tmp_path, "st6_pick.py", "[:k]", "[:k + 1]"), "st6_pick")
    assert len(mod.select_features(GAINS, COLS, 3)) != 3
