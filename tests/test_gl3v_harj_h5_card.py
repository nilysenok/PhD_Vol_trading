"""HARJ H5, карточка и допуск: состав ступеней читается из приложения карточки (единственный источник), одно изменение на ступень (Т7), числа параметров и оценок равны формуле, допуск k ≤ 2 и d, w, m, J (Т9),
ожидания карточки разобраны, карточка совпадает с закоммиченной до счёта (`8314e2ffc`). Реальных рядов не читает."""
from __future__ import annotations

import subprocess
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import s_harj_h5_helpers as H
from models_v2.gl3v.harj_h5 import crit, spec as S

ORDER = ["1a", "1b", "1v", "2", "3", "4", "5", "6"]
EST = {"1a": (15, 25), "1b": (15, 25), "1v": (15, 25), "2": (18, 30), "3": (66, 110), "4": (63, 105), "5": (63, 105), "6": (105, 189)}


def test_ladder_from_card_has_eight_steps_in_card_order():
    assert [s.n for s in S.LADDER] == ORDER and [s.n for s in S.TO_COUNT] == ORDER[:-1]
    assert [s.rid for s in S.LADDER] == [f"LS.H5.{n}" for n in ORDER[:-1]] + ["T1c10.E1"]
    assert S.BY_N["6"].ready and not any(s.ready for s in S.TO_COUNT)


def test_each_step_differs_from_previous_by_exactly_one_field():
    """Т7: форма, калибровка, свободный член, k, скачки, общий наклон — ровно одно поле на соседнюю пару."""
    for a, b in zip(S.LADDER, S.LADDER[1:]):
        assert sum(x != y for x, y in zip(a.fields, b.fields)) == 1, (a.n, b.n)


def test_mutant_two_fields_in_one_step_is_caught():
    a, b = S.BY_N["3"], replace(S.BY_N["4"], k=1)
    assert sum(x != y for x, y in zip(a.fields, b.fields)) == 2


def formula_params(st: S.Step) -> int:
    slopes = 3 if not st.wm else 2
    return slopes + st.skachki + (17 if st.svob == "fe" else 1) + (1 if st.kal in ("sig", "KL1") else 0)


@pytest.mark.parametrize("n", ORDER)
def test_card_params_equal_formula_and_estimates_equal_card_numbers(n):
    st = S.BY_N[n]
    assert st.param == formula_params(st)
    assert (S.estimates(st, "dev"), S.estimates(st, "full")) == EST[n]


def clean_frame():
    return H.const_frame(0.5, "dev")


def test_admission_clean_step_passes_and_mutants_refused():
    """Т9: k = 9 не допускается; ступень без скачка не допускается; нет закрытых пар — отказ; нет ряда / прогноз ≤ 0 — отказ."""
    fr = clean_frame()
    for st in S.LADDER:
        assert crit.admission(st, [], fr) == []
    st = S.BY_N["2"]
    assert crit.admission(replace(st, k=9), [], fr)
    assert crit.admission(replace(st, skachki=0), [], fr)
    assert crit.admission(st, ["якорь 2019: в обучении цель t⁺ 2019-01-03 (граница — 1 января 2019)"], fr)
    assert crit.admission(st, [], fr.iloc[:0])
    assert crit.admission(st, [], fr.assign(f=-1.0))
    assert crit.admission(st, [], fr.assign(f=np.nan))


def test_expectation_parse_and_hit_known_answers():
    lo, hi, kind = S.expectation(S.BY_N["1a"])
    assert (lo, hi, kind) == (0.63, 0.85, "оценка") and S.in_expectation(S.BY_N["1a"], 0.7) and not S.in_expectation(S.BY_N["1a"], 0.9)
    lo, hi, kind = S.expectation(S.BY_N["6"])
    assert kind == "записано" and S.in_expectation(S.BY_N["6"], 0.63338) and not S.in_expectation(S.BY_N["6"], 0.6334)


def test_card_is_the_committed_one():
    """Карточка в рабочем дереве = закоммиченная до счёта (`8314e2ffc`): счёт по изменённой карточке запрещён."""
    got = subprocess.run(["git", "hash-object", str(S.CARD)], capture_output=True, text=True, cwd=S.ROOT).stdout.strip()
    want = subprocess.run(["git", "rev-parse", "8314e2ffc:docs/plany/harj/LESTNICA_SNIZU.md"], capture_output=True, text=True, cwd=S.ROOT).stdout.strip()
    assert got and got == want


def test_targets_constants_are_the_owners():
    assert (S.TARGET, S.CORRIDOR, S.GOAL_2019, S.H) == (0.740, (0.703, 0.740), 0.413, 5)
    assert S.DEV_YEARS == tuple(range(2017, 2022)) and S.FULL_YEARS == tuple(range(2017, 2026))


def test_gate_is_inclusive_and_none_does_not_pass():
    assert crit.passes(0.74) and crit.passes(0.7399) and not crit.passes(0.7400001) and not crit.passes(None)


def test_unknown_lest_rows_are_not_mixed_in():
    text = S.CARD.read_text(encoding="utf-8")
    assert "h1;1a;lvl" in text and len(S.parse_card(text)) == 8
    with pytest.raises(SystemExit):
        S.parse_card("нет блока")
    assert pd.Series([s.n for s in S.parse_card(text)]).is_unique
