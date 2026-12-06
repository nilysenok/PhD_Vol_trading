"""HARJ-CENTR, T1: порог `k_up` на известном ответе. Синтетика: цель = λ-функция признаков, поэтому прогноз ŷ в шкале формы равен y^λ строки; границы фильтра (min, max цели обучения бумаги и якоря) считаются здесь независимо
(`train_hi`). Замен сверху при k = 0,8 / 1 / 1,5 обязано быть ровно столько, сколько строк с y^λ > k · max; всех замен — плюс строки ниже min. Мутанты: порог к min; k не применяется (в замене); k не доходит до признака `up`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_dvizhok as CD
from tests.test_gl3v_harj_centr_kit import cell, killed_assert, load_mutant, synth, train_hi

TK = ("AFLT", "ALRS", "HYDR")
CD_MOD = "models_v2.gl3v.harj_centr.ct_dvizhok"


@pytest.fixture(scope="module")
def panel():
    return synth(0.5, (1, 2), spike=("AFLT", "2018-03-12"), tickers=TK)


def expected(p: pd.DataFrame, c, h: int, fr: pd.DataFrame) -> tuple:
    """(замен сверху, всего замен) — независимый счёт по бумаге и якорю."""
    up = low = 0
    for (t, a), g in fr.groupby(["ticker", "anchor"]):
        lo, hi = train_hi(p, c, h, t, pd.Timestamp(a))
        z = g["rv"].to_numpy() ** c.lam
        up += int((z > c.k_up * hi).sum())
        low += int(((z < lo) & ~(z > c.k_up * hi)).sum())
    return up, up + low


def check_threshold(CDm, p: pd.DataFrame, k: float, want_up=None) -> int:
    c = cell(0.5, (1, 2), 66, k)
    fr, _ = CDm.forecast(p, c, 5, "dev", tickers=TK)
    up, total = expected(p, c, 5, fr)
    assert int(fr["up"].sum()) == up, f"k={k}: замен сверху {int(fr['up'].sum())}, независимый счёт {up}"
    assert int(fr["repl"].sum()) == total, f"k={k}: замен всего {int(fr['repl'].sum())}, независимый счёт {total}"
    assert want_up is None or up == want_up
    return up


def test_known_answer_counts_for_k_08_10_15(panel):
    ups = [check_threshold(CD, panel, k) for k in (0.8, 1.0, 1.5)]
    assert ups[0] > ups[1] > ups[2] > 0, ups  # порог режет по-разному, и шок остаётся выше даже 1,5 · max


def test_replacement_is_train_mean_of_shape_scale(panel):
    c = cell(0.5, (1, 2), 66, 1.0)
    fr, info = CD.forecast(panel, c, 5, "dev", tickers=TK)
    r = fr[fr["repl"]].iloc[0]
    a = info[r["anchor"]][r["ticker"]]
    assert a["repl"] > 0 and np.isfinite(r["f"]) and r["f"] > 0


@pytest.mark.parametrize("old,new,tag", [("(z > k_up * hi)", "(z > k_up * lo)", "kmin"), ("(z > k_up * hi)", "(z > hi)", "nok")])
def test_mutants_of_filter_are_caught(panel, old, new, tag):
    m = load_mutant(CD_MOD, old, new, tag)
    assert killed_assert(check_threshold, m, panel, 1.5) or killed_assert(check_threshold, m, panel, 0.8)


def test_mutant_k_not_in_up_flag_is_caught(panel):
    m = load_mutant(CD_MOD, "hi_k = c.k_up * float(yt[i].max())", "hi_k = float(yt[i].max())", "hik")
    assert killed_assert(check_threshold, m, panel, 1.5)


def test_filter_unit_known_values():
    z = np.array([0.5, 1.0, 1.04, 1.06, 2.0, np.nan, -1.0])
    out, bad = CD.filt(z, 0.0, 1.0, 0.7, 1.05)
    assert bad.tolist() == [False, False, False, True, True, True, True]  # выше 1,05, не конечный, ниже min
    assert out[3] == 0.7 and out[2] == 1.04
    _, bad1 = CD.filt(z, 0.0, 1.0, 0.7, 1.0)
    assert bad1.tolist() == [False, False, True, True, True, True, True]
