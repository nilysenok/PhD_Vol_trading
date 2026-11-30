"""Р8-K1: мутанты карточки № 2, 3, 4, 8 и № 35 на синтетическом своде и на реальных строках."""
import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1 import events as E


def _svod(tmp_path, rows):
    p = tmp_path / "s.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_mut8_not_godna_or_zero_dps_never_in_set(tmp_path):
    rows = [dict(ticker="A", record_date="2019-05-01", announce_pit="2019-04-01", dps_rub=1.0, godna_korr=1),
            dict(ticker="B", record_date="2019-05-01", announce_pit="2019-04-01", dps_rub=1.0, godna_korr=0),
            dict(ticker="C", record_date="2019-05-01", announce_pit="2019-04-01", dps_rub=0.0, godna_korr=1),
            dict(ticker="D", record_date="2019-05-01", announce_pit=None, dps_rub=1.0, godna_korr=1)]
    assert list(E.read_svod(_svod(tmp_path, rows))["ticker"]) == ["A"]


def test_mut2_mut3_announce_pit_taken_from_file_not_record_date(tmp_path):
    rows = [dict(ticker="A", record_date="2019-05-01", announce_pit="2019-04-20", dps_rub=1.0, godna_korr=1)]
    ev = E.read_svod(_svod(tmp_path, rows))
    assert ev["announce_pit"].iloc[0] == pd.Timestamp("2019-04-20") != ev["record_date"].iloc[0]


def test_mut4_t_plus_one_instead_of_two_before_2023_shifts_gap():
    cal = pd.bdate_range("2019-01-01", "2019-12-31").to_numpy("datetime64[ns]")
    rec = pd.Timestamp("2019-06-18")
    g2 = EV.gap_date(rec, cal)
    mut_lag1 = pd.Timestamp(cal[int(np.searchsorted(cal, np.datetime64(rec), side="right")) - 1])
    assert g2 != mut_lag1 and g2 < mut_lag1


def test_real_rows_have_gap_and_announce_not_after_gap():
    cal = np.unique(pd.bdate_range("2017-01-01", "2021-12-31").to_numpy("datetime64[ns]"))
    ev = EV.with_gap(E.load(True), cal)
    ev = ev[ev["gap"] <= "2021-12-31"]
    assert len(ev) == 119 and (ev["announce_pit"] <= ev["gap"]).mean() > 0.95
