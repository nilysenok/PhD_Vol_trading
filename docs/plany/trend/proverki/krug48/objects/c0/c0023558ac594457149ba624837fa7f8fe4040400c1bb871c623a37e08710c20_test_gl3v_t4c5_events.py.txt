"""Р5-T4C5: события отсечки и K1 — известные ответы на синтетике, мутанты № 1, 2, 3, 4, 5 карточки C5 (разд. 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fastbt import dividendy
from models_v2.gl3v.t4c5 import events as EV

CAL = np.array(pd.bdate_range("2019-01-01", "2024-12-31").to_numpy(), dtype="datetime64[ns]")
D0 = pd.Timestamp("2019-06-10")


def _ev(announce, gap, dps=10.0):
    return pd.DataFrame({"ticker": ["A"], "record_date": [gap], "dps": [dps], "announce_pit": [pd.Timestamp(announce)], "gap": [pd.Timestamp(gap)]})


def _fr(d=D0, tp=None):
    return pd.DataFrame({"date": [d], "ticker": ["A"], "tp": [tp or d + pd.Timedelta(days=1)]})


def _close(vals):
    return pd.DataFrame({"ticker": "A", "date": list(vals), "close": list(vals.values())})


def test_g2_known_answer_uses_close_of_d_not_t_plus():
    ev = _ev("2019-05-01", "2019-06-11")
    got = EV.g2_rows(_fr(), ev, _close({D0: 100.0, D0 + pd.Timedelta(days=1): 50.0}))
    assert got[0] == pytest.approx(np.log(0.9) ** 2)                       # № 3: P по t⁺ дал бы ln(0.8)²
    assert abs(got[0] - np.log(0.8) ** 2) > 1e-3


def test_g2_announce_after_d_is_ignored_mutant_1():
    close = _close({D0: 100.0})
    assert EV.g2_rows(_fr(), _ev("2019-06-11", "2019-06-11"), close)[0] == 0.0     # объявлено в t⁺ > d: строка — база
    assert EV.g2_rows(_fr(), _ev("2019-06-10", "2019-06-11"), close)[0] > 0.0      # ровно d — допустимо


def test_g2_sum_of_dps_same_day_and_other_gap_day_untouched():
    ev = pd.concat([_ev("2019-05-01", "2019-06-11", 6.0), _ev("2019-05-02", "2019-06-11", 4.0)], ignore_index=True)
    assert EV.g2_rows(_fr(), ev, _close({D0: 100.0}))[0] == pytest.approx(np.log(0.9) ** 2)
    assert EV.g2_rows(_fr(tp=pd.Timestamp("2019-06-12")), ev, _close({D0: 100.0}))[0] == 0.0     # № 2: гэп ±1 сессия — не та строка


def test_g2_dps_not_below_price_row_unchanged():
    assert EV.g2_rows(_fr(), _ev("2019-05-01", "2019-06-11", 100.0), _close({D0: 100.0}))[0] == 0.0
    assert EV.g2_rows(_fr(), _ev("2019-05-01", "2019-06-11"), _close({D0 - pd.Timedelta(days=9): 100.0}))[0] == 0.0     # нет цены дня d


def test_apply_k1_is_in_levels_mutant_4():
    lf, g2 = np.array([np.log(1e-4)]), np.array([1e-3])
    assert np.exp(EV.apply_k1(lf, g2))[0] == pytest.approx(1e-4 + 1e-3)
    assert not np.isclose(np.exp(lf + g2)[0], 1e-4 + 1e-3)                  # № 4: g² к ln F дал бы 1.001e-4


def test_load_svod_drops_ungodnye_mutant_5(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("ticker,record_date,dps_rub,announce_pit,godna,prichina,godna_korr\nA,2019-06-11,5,2019-05-01,1,,1\nA,2019-07-11,5,2019-05-01,0,x,0\nA,2019-08-11,0,2019-05-01,1,,1\n", encoding="utf-8")
    assert list(EV.load_svod(p)["record_date"]) == [pd.Timestamp("2019-06-11")]


@pytest.mark.parametrize("rec", ["2019-06-14", "2019-06-15", "2022-05-13", "2023-07-31", "2023-09-04"])
def test_gap_date_equals_first_day_after_project_last_cum(rec, monkeypatch):
    monkeypatch.setattr(dividendy, "_calendar", lambda: CAL)
    r = pd.Timestamp(rec)
    cum = dividendy.last_cum(pd.Series([r]))[0]
    assert EV.gap_date(r, CAL) == pd.Timestamp(CAL[int(np.searchsorted(CAL, np.datetime64(cum), side="right"))])


def test_gap_date_outside_calendar_is_nat():
    assert pd.isna(EV.gap_date(pd.Timestamp("2018-01-05"), CAL)) and pd.isna(EV.gap_date(pd.Timestamp("2025-03-03"), CAL))


def test_placebo_shift_plus_10_sessions_no_wrap_and_perm_stays_in_year():
    ev = _ev("2019-05-01", "2019-06-11")
    cal_t = {"A": CAL}
    s = EV.shift_sessions(ev, cal_t, 10)
    assert s["gap"][0] == pd.Timestamp("2019-06-25") and s["announce_pit"][0] == pd.Timestamp("2019-05-15")
    last = _ev("2024-12-01", "2024-12-31")
    assert len(EV.shift_sessions(last, cal_t, 10)) == 0                      # за концом ряда — отброшено, без переноса
    p = [EV.permute_in_year(ev, cal_t, k)["gap"][0] for k in range(1, 20)]
    assert all(g.year == 2019 for g in p) and len(set(p)) > 5
    assert EV.permute_in_year(ev, cal_t, 3)["gap"][0] == EV.permute_in_year(ev, cal_t, 3)["gap"][0]
