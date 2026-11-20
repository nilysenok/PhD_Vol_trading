"""Тестировщик HT, G2: таблица 2 — известный ответ на синтетике (годы, активные даты, вклад 24.02.2022 = d_t/n, без даты, без 22 лучших для DRe).
Мутанты: вклад не d_t/n, 22 худших вместо лучших, выброшенная/добавленная дата, активные даты по другому ряду, база процента."""
import numpy as np
import pandas as pd
import pytest

import s18_dre_helpers as X

H = X.HT


@pytest.fixture(scope="module")
def case():
    ls, tp, act = X.syn(3)
    ls[H.DRE] = ls[H.DRE].copy()
    ls[H.DRE][tp == X.DAY] = ls[H.W9][tp == X.DAY] + 0.4          # день 24.02.2022 заметно ухудшает DRe
    return ls, tp, act, H.t2(ls, tp, act)


def rows(t2, base, item):
    return t2[(t2["base"] == base) & (t2["item"] == item)]


@pytest.mark.parametrize("base", [H.W9, H.DRR])
def test_day_contribution_is_d_t_over_n_and_pp(case, base):
    ls, tp, act, t2 = case
    day = np.asarray(tp == X.DAY)
    d_t, n = float((ls[H.DRE] - ls[base])[day][0]), len(tp)
    r = rows(t2, base, "day").iloc[0]
    assert r["contrib_abs"] == pytest.approx(d_t / n, rel=1e-12)
    assert r["contrib_pp"] == pytest.approx(100 * (d_t / n) / ls[base].mean(), rel=1e-12)
    assert r["qlike_dre"] == pytest.approx(ls[H.DRE][day][0]) and r["qlike_base"] == pytest.approx(ls[base][day][0]) and r["active_n"] == int(act[day].sum())


@pytest.mark.parametrize("base", [H.W9, H.DRR])
def test_without_day_known_answer(case, base):
    ls, tp, act, t2 = case
    keep = np.asarray(tp != X.DAY)
    a, b = ls[H.DRE][keep], ls[base][keep]
    r = rows(t2, base, "no_day").iloc[0]
    assert r["n"] == len(tp) - 1 and r["active_n"] == int(act[keep].sum())
    assert r["qlike_dre"] == pytest.approx(a.mean()) and r["delta_pct"] == pytest.approx(100 * (a.mean() - b.mean()) / b.mean(), rel=1e-10)
    ci = X.S.boot_ci(a, b, X.S.idx_for(len(a)))
    assert (r["lo90_pct"], r["hi90_pct"]) == pytest.approx((ci["lo90"], ci["hi90"])) and r["p_dm"] == pytest.approx(X.nw_p(a, b), rel=1e-9)


@pytest.mark.parametrize("base", [H.W9, H.DRR])
def test_without_22_best_days_for_dre_known_answer(case, base):
    ls, tp, act, t2 = case
    d = ls[H.DRE] - ls[base]
    best = np.argsort(d)[:22]                      # наибольший выигрыш DRe = наименьшая d_t (наибольшая −d_t)
    keep = np.ones(len(tp), bool)
    keep[best] = False
    a, b = ls[H.DRE][keep], ls[base][keep]
    r = rows(t2, base, "no_top22").iloc[0]
    assert r["n"] == len(tp) - 22 and r["key"] == str(len(tp) - 22) and r["active_n"] == int(act[keep].sum())
    assert r["delta_pct"] == pytest.approx(100 * (a.mean() - b.mean()) / b.mean(), rel=1e-10) and r["p_dm"] == pytest.approx(X.nw_p(a, b), rel=1e-9)
    assert all(str(tp[i].date()) in r["note"] for i in best) and r["delta_pct"] > rows(t2, base, "all").iloc[0]["delta_pct"]   # без лучших дней результат хуже


def test_all_row_and_active_counts(case):
    ls, tp, act, t2 = case
    for b in (H.W9, H.DRR):
        r = rows(t2, b, "all").iloc[0]
        assert r["n"] == len(tp) and r["active_n"] == int(act.sum())
        assert r["delta_pct"] == pytest.approx(100 * (ls[H.DRE].mean() - ls[b].mean()) / ls[b].mean(), rel=1e-10)


def test_years_known_answer_counts_active_and_delta(case):
    ls, tp, act, t2 = case
    for b in (H.W9, H.DRR):
        yr = t2[(t2["base"] == b) & (t2["item"] == "period")].set_index("key")
        for y in range(2018, 2026):
            m = np.asarray(tp.year == y)
            o = yr.loc[str(y)]
            assert o["n"] == m.sum() and o["active_n"] == act[m].sum()
            assert o["delta_pct"] == pytest.approx(100 * (ls[H.DRE][m].mean() / ls[b][m].mean() - 1), rel=1e-10)
            assert o["contrib_pp"] == pytest.approx(100 * (ls[H.DRE][m] - ls[b][m]).sum() / (len(tp) * ls[b].mean()), rel=1e-10)
            assert o["contrib_abs"] == pytest.approx((ls[H.DRE][m] - ls[b][m]).sum() / len(tp), rel=1e-10)
        assert yr["n"].sum() == len(tp) and yr["active_n"].sum() == act.sum()          # периоды покрывают все даты без пересечений
        tot = rows(t2, b, "all").iloc[0]["delta_pct"]
        assert yr["contrib_pp"].sum() == pytest.approx(tot, abs=1e-10)                  # Σ вкладов = Δ


def test_active_dates_are_taken_from_argument_not_recomputed(case):
    ls, tp, act, t2 = case
    t2n = H.t2(ls, tp, np.zeros(len(tp), bool))
    assert (t2n["active_n"] == 0).all() and rows(t2, H.W9, "all").iloc[0]["active_n"] == int(act.sum())


def test_dropped_added_date_changes_counts_and_tie_identity():
    ls, tp, act = X.syn(4)
    n = len(tp)
    t_cut = H.t2({k: v[1:] for k, v in ls.items()}, tp[1:], act[1:])
    assert rows(t_cut, H.W9, "all").iloc[0]["n"] == n - 1 and rows(t_cut, H.W9, "day").iloc[0]["n"] == n - 1


def test_two_days_without_unique_24_feb_is_refused():
    ls, tp, act = X.syn(5)
    with pytest.raises(SystemExit):
        H.t2({k: v[tp != X.DAY] for k, v in ls.items()}, tp[tp != X.DAY], act[tp != X.DAY])


def test_ranking_uses_dre_gain_not_loss(case):
    ls, tp, act, t2 = case
    r = rows(t2, H.W9, "no_top22").iloc[0]
    worst = np.argsort(-(ls[H.DRE] - ls[H.W9]))[:22]
    assert not all(str(tp[i].date()) in r["note"] for i in worst)
    assert isinstance(r["note"], str) and pd.notna(r["note"])
