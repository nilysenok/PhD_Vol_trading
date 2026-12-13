"""Р4-T23S: регистрация кандидатов до счёта; боевой реестр не затрагивается; ключи различают кандидатов."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.us import spec as S


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    p, read0, reg0 = tmp_path / "R.csv", reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


def test_register_writes_card_series_and_six_calibrations_once(tmpreg):
    real = reestr.REESTR.stat().st_size
    assert S.register("X2") == 8
    ids = [r["id"] for r in reestr.read(tmpreg)]
    assert ids[0] == "US.CARD" and "US.X2" in ids and {f"US.X2.{v}" for v in S.VARIANTS} <= set(ids)
    assert S.register("X2") == 0 and len(reestr.read(tmpreg)) == 8 and reestr.REESTR.stat().st_size == real


def test_registered_gate_refuses_unregistered_and_changed_key(tmpreg, monkeypatch):
    with pytest.raises(SystemExit):
        S.registered("X2")
    S.register("X2")
    S.registered("X2")
    monkeypatch.setitem(S.CAND, "X2", ("XGB", "иное", (50, 5)))  # мутация: параметры изменены после регистрации
    with pytest.raises(SystemExit):
        S.registered("X2")


def test_l1_has_no_series_row_and_keys_differ_between_candidates(tmpreg):
    assert [p[0] for p in S.pairs_of("L1")] == [f"US.L1.{v}" for v in S.VARIANTS]  # ряд L1 зарегистрирован циклом 6
    assert len({S.params_sha(k) for k in S.CAND}) == len(S.CAND)
    assert S.cal_params_sha("X1", "KL1") != S.cal_params_sha("X1", "KL2") != S.cal_params_sha("X2", "KL2")
