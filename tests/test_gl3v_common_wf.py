"""L0-T: скользящий контроль (wf): очистка по t⁺, подшаги Q/M, режим diss, окно; известные ответы и мутанты."""
from __future__ import annotations

import gl3v_helpers as H
import numpy as np
import pandas as pd
import pytest

A_TRAIN_T = "assert len(train) == 0 or tp[train].max() < start\n"
A_TRAIN_D = "assert len(train) == 0 or date[train].max() < pd.Timestamp(year - 1, 1, 1)\n"


def _pr(n=1300):
    return H.panel_pairs(n, lead=5)


def _ids(pr, mask):
    return pr.index[mask].to_numpy()


def props(wf):
    """Все инварианты wf на синтетике; AssertionError (или иное исключение) — модуль неверен."""
    pr = _pr()
    date, tp = pr["date"], pr["tp"]
    # purged, год: обучение = пары с t⁺ <= 31.12.(Y−1); тест = год даты t; val нет
    for y in (2018, 2019, 2020, 2021):
        s = wf.split(pr, y)
        edge = pd.Timestamp(y - 1, 12, 31)
        assert np.array_equal(s.train, _ids(pr, tp <= edge)), f"purged Y={y}: обучение не = t⁺ <= 31.12"
        assert np.array_equal(s.test, _ids(pr, date.dt.year == y))
        assert s.val is None and s.start == pd.Timestamp(y, 1, 1) and s.year == y
        cut_off = _ids(pr, (date <= edge) & (tp > edge))
        assert len(cut_off) >= 3 and not np.isin(cut_off, s.train).any(), "пары с t <= 31.12, t⁺ > 31.12 обязаны выпасть"
        assert (tp[s.train] < s.start).all()
    # skip_years: граница на год назад
    s = wf.split(pr, 2020, skip_years=1)
    assert np.array_equal(s.train, _ids(pr, tp <= pd.Timestamp(2018, 12, 31)))
    # подшаги: граница = начало подшага − 1 день по t⁺; тест — даты внутри подшага
    for fq, k, mths in (("Q", 4, 3), ("M", 12, 1)):
        subs = [wf.split(pr, 2019, freq=fq, sub=i) for i in range(k)]
        for i, st in enumerate(subs):
            start = pd.Timestamp(2019, 1 + i * mths, 1)
            end = start + pd.DateOffset(months=mths)
            assert st.start == start
            assert np.array_equal(st.train, _ids(pr, tp <= start - pd.Timedelta(days=1))), f"{fq} sub={i}: обучение"
            assert np.array_equal(st.test, _ids(pr, (date >= start) & (date < end))), f"{fq} sub={i}: тест"
            assert (tp[st.train] < start).all()
        allt = np.concatenate([s.test for s in subs])
        assert np.array_equal(np.sort(allt), wf.split(pr, 2019).test), f"{fq}: тесты подшагов = год без дублей"
        assert all(len(a.train) <= len(b.train) for a, b in zip(subs, subs[1:]))
    # diss: год t < Y−1, val = Y−1, тест = Y, очистки по t⁺ НЕТ
    for y in (2019, 2021):
        s = wf.split(pr, y, mode="diss")
        yr = date.dt.year
        assert np.array_equal(s.train, _ids(pr, yr < y - 1))
        assert np.array_equal(s.val, _ids(pr, yr == y - 1))
        assert np.array_equal(s.test, _ids(pr, yr == y))
        assert s.start == pd.Timestamp(y, 1, 1)
    sd = wf.split(pr, 2019, mode="diss")
    boundary = _ids(pr, (date.dt.year == 2017) & (tp > pd.Timestamp(2017, 12, 31)))
    assert len(boundary) and np.isin(boundary, sd.train).all(), "diss не очищает по t⁺ (прежняя процедура диссертации)"
    # окно: пары с датой t строго позже (T_end − k лет)
    w = wf.split(pr, 2020, window=1)
    assert pd.Timestamp(2018, 12, 31) not in set(date[w.train]) and pd.Timestamp(2019, 1, 1) in set(date[w.train])
    assert np.array_equal(w.train, _ids(pr, (tp <= pd.Timestamp(2019, 12, 31)) & (date > pd.Timestamp(2018, 12, 31))))
    w2 = wf.split(pr, 2020, window=2)
    assert len(w.train) < len(w2.train) < len(wf.split(pr, 2020).train)
    wd = wf.split(pr, 2020, mode="diss", window=1)  # T_end = 31.12.(Y−2) = 2018-12-31
    assert np.array_equal(wd.train, _ids(pr, (date.dt.year < 2019) & (date > pd.Timestamp(2017, 12, 31))))
    # ошибки входа
    for kw in ({"mode": "x"}, {"freq": "H"}, {"freq": "Q", "sub": 4}, {"freq": "M", "sub": 12}, {"freq": "Q", "skip_years": 1},
               {"mode": "diss", "freq": "Q"}, {"mode": "diss", "sub": 1}, {"window": 0}, {"window": 1.5}, {"sub": 1}):
        try:
            wf.split(pr, 2019, **kw)
        except ValueError:
            continue
        raise AssertionError(f"split{kw} обязан бросать ValueError")
    # walk: порядок, пропуск пустых подшагов, число шагов
    assert [s.year for s in wf.walk(pr, "dev")] == [2017, 2018, 2019, 2020, 2021]
    assert len(list(wf.walk(pr, "dev", freq="Q"))) == 20 and len(list(wf.walk(pr, "dev", freq="M"))) == 60
    short = H.panel_pairs(480, lead=5)  # 2017–2018: годы 2019+ без тестовых пар
    assert [s.year for s in wf.walk(short, "full")] == [2017, 2018]
    assert [s.year for s in wf.walk(short, "full", mode="diss")] == [2017, 2018]
    assert wf.STEPS["dev"] == (2017, 2018, 2019, 2020, 2021) and wf.STEPS["full"][-1] == 2026


def test_wf_real_passes():
    props(H.real("wf"))


MUTANTS = {
    "purged_cleans_by_t_not_tplus": [("pr.index[tp <= edge].to_numpy()", "pr.index[date <= edge].to_numpy()")],
    "purged_by_t_and_no_assert": [("pr.index[tp <= edge].to_numpy()", "pr.index[date <= edge].to_numpy()"), (A_TRAIN_T, "pass\n")],
    "substep_sees_pair_after_start": [("edge = start - pd.Timedelta(days=1)", "edge = end - pd.Timedelta(days=1)"), (A_TRAIN_T, "pass\n")],
    "boundary_tplus_equals_start_allowed": [("edge = start - pd.Timedelta(days=1)", "edge = start"), (A_TRAIN_T, "pass\n")],
    "skip_years_ignored": [(" - pd.DateOffset(years=skip_years)\n", "\n")],
    "diss_train_overlaps_val": [("pr.index[date.dt.year < year - 1].to_numpy()", "pr.index[date.dt.year <= year - 1].to_numpy()"),
                                (A_TRAIN_D, "pass\n")],
    "diss_val_wrong_year": [("val = pr.index[date.dt.year == year - 1]", "val = pr.index[date.dt.year == year - 2]")],
    "diss_purges_by_tplus": [("train = pr.index[date.dt.year < year - 1].to_numpy()",
                              "train = pr.index[(date.dt.year < year - 1) & (tp < pd.Timestamp(year - 1, 1, 1))].to_numpy()")],
    "window_boundary_inclusive": [("> t_end - pd.DateOffset(years=int(window))", ">= t_end - pd.DateOffset(years=int(window))")],
    "window_ignored": [("    if window is None:\n        return idx\n", "    return idx\n")],
    "quarter_is_two_months": [('"Q": 3', '"Q": 2')],
    "test_period_includes_next_start": [("(date < end)", "(date <= end)")],
    "walk_keeps_empty_steps": [("if len(st.test):", "if True:")],
    "dev_steps_reach_2022": [("tuple(range(2017, 2022))", "tuple(range(2017, 2023))")],
}


@pytest.mark.parametrize("tag", sorted(MUTANTS))
def test_wf_mutant_caught(tag):
    mod = H.mutant("wf", *MUTANTS[tag], tag=tag)
    with pytest.raises(Exception):
        props(mod)
