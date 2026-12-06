"""HARJ-CENTR, T6: окно оценки в месяцах (в том числе не кратных шести: 60, 62, 63, 66, 69, 72). Известный ответ: число обучающих пар бумаги на якоре равно независимому счёту по датам (месяцы — арифметикой: дата в
[D − 1 год − окно, D − 1 год)); обучение закрыто к началу якоря (`pit_check` движка). Панель идёт до 2025, чтобы граница окна лежала внутри данных (с 2022 года). Мутанты: окно на месяц длиннее; окно в целых годах;
граница обучения сдвинута на месяц вперёд (цель после границы)."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_spec as S
from tests.test_gl3v_harj_centr_kit import cell, killed, killed_assert, load_mutant, n_expected, synth

TK = ("AFLT", "ALRS")
CD_MOD, SP_MOD = "models_v2.gl3v.harj_centr.ct_dvizhok", "models_v2.gl3v.harj_centr.ct_spec"


@pytest.fixture(scope="module")
def panel():
    return synth(0.5, (1, 3), end="2025-12-31", tickers=TK)


def check_window(CDm, mk, p: pd.DataFrame, months: int, h: int = 5) -> None:
    c = mk(months)
    _, info = CDm.forecast(p, c, h, "full", tickers=TK)
    bound = 0
    for label, v in info.items():
        d = pd.Timestamp(label)
        for t in TK:
            want = n_expected(p, c, h, t, d)
            assert v[t]["n"] == want, f"окно {months} мес., якорь {label}, {t}: пар {v[t]['n']}, независимый счёт {want}"
            bound += d.year >= 2022
    assert bound > 0


@pytest.mark.parametrize("months", [60, 62, 63, 66, 69, 72])
def test_train_window_in_months_known_answer(panel, months):
    check_window(CD, lambda m: cell(0.5, (1, 3), m), panel, months)


def test_window_changes_train_size_and_pit_ok(panel):
    sizes = {}
    for m in (60, 63, 66):
        _, info = CD.forecast(panel, cell(0.5, (1, 3), m), 5, "full", tickers=TK)
        sizes[m] = info["2024-01-01"]["AFLT"]["n"]
        assert pd.Timestamp(info["2024-01-01"]["_pit"]["max_tp"]) < pd.Timestamp("2024-01-01")
    assert sizes[60] < sizes[63] < sizes[66]


def test_okno_let_is_months_over_twelve():
    assert cell(0.5, (), 63).okno_let == 5.25 and cell(0.5, (), 69).okno_let == 5.75 and round(12 * cell(0.5, (), 62).okno_let) == 62


@pytest.mark.parametrize("old,new,tag", [("return self.okno_mes / 12", "return (self.okno_mes + 1) / 12", "plus1"), ("return self.okno_mes / 12", "return self.okno_mes // 12", "years")])
def test_mutants_window_length_caught(panel, old, new, tag):
    m = load_mutant(SP_MOD, old, new, tag)
    assert killed_assert(check_window, CD, lambda mo: m.Kl("K99.T", 0.5, (1, 3), mo, 1.0), panel, 63)


def test_mutant_boundary_shifted_forward_caught(panel):
    m = load_mutant(CD_MOD, "m = E.train_mask(c, d, date, base)", "m = E.train_mask(c, d + pd.DateOffset(months=3), date, base)", "bnd")
    assert killed(check_window, m, lambda mo: cell(0.5, (1, 3), mo), panel, 66)


@pytest.mark.parametrize("bad", [0, -3, 1.5])
def test_window_validated(bad):
    with pytest.raises(SystemExit):
        S.check_cell(S.Kl("K99.T", 0.5, (), bad, 1.0))
