"""Р5-C7A, K7-2: Г0 — известный ответ на синтетике (месяцы, доля активных строк, прогрев) и повтор на реальных входах."""
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import g0, inputs as I


def synth(n=70):
    days = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame({"date": days[:-1], "ticker": "A", "tp": days[1:]})


def test_months_known_answer_rows_and_active_share():
    fr = synth()
    pt = g0.months(fr)
    assert pt["строк"].sum() == len(fr) and list(pt["месяц"][:3]) == [201801, 201802, 201803]
    a = g0.active_share(pt.assign(active=[False, True, True][:len(pt)] + [True] * max(0, len(pt) - 3)))
    assert a["строк"] == len(fr) and a["активных месяцев"] == len(pt) - 1
    assert a["доля активных строк"] == pytest.approx(1 - pt["строк"].iloc[0] / len(fr))
    assert a["первый активный D"] == "2018-02-01"


def test_active_share_none_active():
    pt = g0.months(synth(30))
    a = g0.active_share(pt)
    assert a["доля активных строк"] == 0.0 and a["первый активный D"] is None and a["дат в нём"] is None


def test_warmup_2016_needs_all_three_roles():
    f = pd.DataFrame({"первая дата в файлах": pd.to_datetime(["2016-01-04", "2017-01-03", "2016-01-04"]), "первая дата": pd.to_datetime(["2017-01-03"] * 3)})
    assert not g0.warmup_2016(f)
    assert g0.warmup_2016(f.assign(**{"первая дата в файлах": pd.to_datetime(["2016-01-04"] * 3)}))
    assert g0.common_first(f.assign(**{"первая дата": pd.to_datetime(["2017-01-03", "2017-02-01", "2017-01-04"])})) == pd.Timestamp("2017-02-01")


def test_real_h1_g0_numbers_and_no_2016_warmup():
    fd = g0.first_dates(1)
    assert list(fd["роль"]) == ["K", "X", "L"] and g0.common_first(fd) == pd.Timestamp("2017-01-03")
    assert not g0.warmup_2016(fd) and fd["первая дата в файлах"].iloc[0] == pd.Timestamp("2016-01-04")  # ядро имеет 2016, каналы — нет
    pt = g0.months(I.frame(1, "dev"))
    a = g0.active_share(pt)
    assert (a["месяцев"], a["активных месяцев"], a["первый активный D"]) == (60, 47, "2018-02-01")
    assert a["доля активных строк"] == pytest.approx(0.7845, abs=5e-5)
    assert pt["n_dates"].iloc[12] < I.MIN_POOL <= pt["n_dates"].iloc[13]  # 2018-01-03: 251 дата, 2018-02-01: 271


@pytest.mark.parametrize("h,want", [(5, (47, "2018-02-01")), (22, (45, "2018-03-01"))])
def test_real_h5_h22_active_months(h, want):
    a = g0.active_share(g0.months(I.frame(h, "dev")))
    assert (a["активных месяцев"], a["первый активный D"]) == want
