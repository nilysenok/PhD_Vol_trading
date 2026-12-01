"""Р10-TK1S: пересчёт K1s на h1 (dev) и full — пробел, найденный `VERIFY_K1S.md` (мутант m4: 62 теста из 62 зелёные).
Боевой путь `t4k1s.chk` (`check_dev(1)`, `check_full()`); мутанты подменяются через monkeypatch, боевые файлы и реестр не пишутся.

m1 (дата рекомендации вместо утверждения): на h1 неразличим — граница утверждения (реестр − 10) на h1 не связывает; ловится на h5/h22:
`test_gl3v_t4k1s_events.py` (синтетика границы) и `test_gl3v_t4k1s_chk_release.py` (check_dev h5/h22). Здесь это зафиксировано явно, без подгонки."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1 import events as E0
from models_v2.gl3v.t4k1s import chk, events as E


def test_honest_h1_dev_recomputed_bitwise_from_inputs():
    assert chk.check_dev(1) == []


def test_honest_full_recomputed_from_inputs():
    assert chk.check_full() == []


def test_mutant_m1_recommendation_date_on_h1_is_indistinguishable(monkeypatch):
    """На h1 неразличим (ловится на h5/h22: test_gl3v_t4k1s_chk_release / _events); фиксируем честно, что h1 такой мутант не видит."""
    monkeypatch.setattr(E, "with_approval", lambda ev, approval=True: ev)
    assert chk.check_dev(1) == []


def _shifted_gap(k):
    orig = EV.gap_date
    def gap(record, cal):
        d = orig(record, cal)
        if pd.isna(d):
            return d
        j = int(np.searchsorted(cal, np.datetime64(d))) + k
        return pd.Timestamp(cal[j]) if 0 <= j < len(cal) else pd.NaT
    return gap


@pytest.mark.parametrize("k", [1, -1])
def test_mutant_m2_gap_shift_caught_on_h1(monkeypatch, k):
    monkeypatch.setattr(EV, "gap_date", _shifted_gap(k))
    assert chk.check_dev(1)


def test_mutant_m3_no_consolidation_caught_on_h1_and_full(monkeypatch):
    monkeypatch.setattr(E0, "split_factors", lambda *a, **k: [])
    assert chk.check_dev(1)
    assert chk.check_full()


def test_mutant_m4_t2_after_2023_07_31_caught_on_full(monkeypatch):
    monkeypatch.setattr(EV, "T1_OT", pd.Timestamp.max)
    assert chk.check_full()
