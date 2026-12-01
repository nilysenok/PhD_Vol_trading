"""Р8d-K1S: строгая дата доступности события (утверждение собранием, толкование (133)) — известный ответ на синтетике, на реальном dev и мутант «дата рекомендации вместо утверждения»."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1 import events as E0, inp
from models_v2.gl3v.t4k1s import calc as CA, events as E


def _ev(record="2019-06-18", ann="2019-04-01", dps=10.0):
    return pd.DataFrame({"ticker": ["A"], "record_date": pd.to_datetime([record]), "dps": [dps], "announce_pit": pd.to_datetime([ann])})


def _g2(ev, rows, price=100.0):
    cal = pd.bdate_range("2019-01-01", "2019-12-31").to_numpy("datetime64[ns]")
    e = EV.with_gap(ev, cal)
    gap = e["gap"].iloc[0]
    fr = pd.DataFrame({"date": pd.to_datetime(rows), "ticker": "A", "tp": gap})
    cl = pd.DataFrame({"ticker": "A", "date": pd.to_datetime(rows), "close": price})
    return EV.g2_rows(fr, e, cl)


def test_known_answer_synthetic_approval_boundary_at_record_minus_10():
    ev = E.with_approval(_ev())
    assert ev["announce_pit"].iloc[0] == pd.Timestamp("2019-06-08")                   # реестр − 10 дней, позже рекомендации
    g = _g2(ev, ["2019-06-07", "2019-06-08", "2019-06-11"])
    assert g[0] == 0.0 and g[1] == pytest.approx(np.log1p(-0.1) ** 2) and g[2] == pytest.approx(np.log1p(-0.1) ** 2)


def test_recommendation_later_than_approval_bound_kept():
    ev = E.with_approval(_ev(ann="2019-06-12"))
    assert ev["announce_pit"].iloc[0] == pd.Timestamp("2019-06-12")


def test_mutation_recommendation_date_instead_of_approval_caught_synthetic():
    mut = _g2(E.with_approval(_ev(), approval=False), ["2019-06-07"])
    assert mut[0] > 0.0                                                             # мутант пропускает строку до утверждения; честный путь даёт 0 (тест выше)


def test_all_real_events_have_record_date_none_dropped():
    ev = E.load(True)
    assert E.n_without_date(ev) == 0 and (ev["announce_pit"] >= ev["record_date"] - E.AGM).all()


def test_strict_set_same_164_events_as_k1_on_dev():
    cal = inp.calendar("dev")
    a, b = EV.with_gap(E0.load(True), cal), EV.with_gap(E.load(True), cal)
    assert len(a) == len(b) == 164
    assert (a[["ticker", "record_date", "dps"]].to_numpy() == b[["ticker", "record_date", "dps"]].to_numpy()).all()


@pytest.fixture(scope="module")
def dev_rows():
    out = {}
    X_new, X_old = CA.scope_inputs("dev"), CA.scope_inputs("dev", approval=False)
    for h in (1, 5, 22):
        key = inp.base_key(h, inp.base_ids(h, "main")[0], "dev")
        kk = key[["date", "ticker", "tp"]].reset_index(drop=True)
        out[h] = (kk, EV.g2_rows(kk, X_new["strict"], X_new["close"]), EV.g2_rows(kk, X_old["strict"], X_old["close"]))
    return out


def test_real_dev_row_counts_known_answer_118_99_0(dev_rows):
    assert [int((dev_rows[h][1] > 0).sum()) for h in (1, 5, 22)] == [118, 99, 0]


def test_real_dev_mutation_recommendation_date_caught_on_h5_and_h22(dev_rows):
    assert [int((dev_rows[h][2] > 0).sum()) for h in (1, 5, 22)] == [118, 118, 117]   # прежний K1 по дате рекомендации: различим на h5 и h22


def test_real_h22_event_approved_after_d_is_excluded_known_answer(dev_rows):
    kk, new, old = dev_rows[22]
    i = int(np.flatnonzero(old > 0)[0])
    ev = E.load(True)
    r = ev[(ev["ticker"] == kk["ticker"].iloc[i])]
    rec = r.loc[(r["record_date"] - kk["date"].iloc[i]).abs().idxmin(), "record_date"]
    assert (rec - kk["date"].iloc[i]).days > 10 and old[i] > 0 and new[i] == 0.0     # утверждение позже d: слой на этой строке выключен


def test_real_h5_rows_removed_have_record_more_than_10_days_after_d(dev_rows):
    kk, new, old = dev_rows[5]
    gone = (old > 0) & (new == 0)
    assert gone.sum() == 19
    X = CA.scope_inputs("dev")
    ev = X["strict"].merge(kk[gone].reset_index(drop=True), left_on=["ticker", "gap"], right_on=["ticker", "tp"])
    assert ((ev["record_date"] - ev["date"]).dt.days > 10).all()
    kept = (new > 0)
    ev2 = X["strict"].merge(kk[kept].reset_index(drop=True), left_on=["ticker", "gap"], right_on=["ticker", "tp"])
    assert ((ev2["record_date"] - ev2["date"]).dt.days <= 10).all()


def test_h1_series_equal_old_k1_bitwise(dev_rows):
    _, new, old = dev_rows[1]
    assert np.array_equal(new, old)
