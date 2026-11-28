"""Р5-SIMPLGB: регистрация до счёта; боевой реестр не затрагивается; ключ различает состояния."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3s2 import spec as S


@pytest.fixture
def tmpreg(tmp_path, monkeypatch):
    p, read0, reg0 = tmp_path / "R.csv", reestr.read, reestr.register
    monkeypatch.setattr(reestr, "read", lambda *a, **k: read0(p))
    monkeypatch.setattr(reestr, "register", lambda *a, **k: reg0(*a, path=p, **k))
    return p


def test_register_writes_card_series_and_six_calibrations_once(tmpreg):
    real = reestr.REESTR.stat().st_size
    st = S.state_dict({"feat": "G12"})
    assert S.register("F12", st) == 8
    ids = [r["id"] for r in reestr.read(tmpreg)]
    assert ids[0] == "T3S2.CARD" and "T3S2.F12" in ids and {f"T3S2.F12.{v}" for v in S.VARIANTS} <= set(ids)
    assert S.register("F12", st) == 0 and len(reestr.read(tmpreg)) == 8 and reestr.REESTR.stat().st_size == real


def test_kl0_registers_one_row_and_full_registers_only_series(tmpreg):
    assert S.register("KL0", S.state_dict()) == 2
    assert S.register("F12", S.state_dict({"feat": "G12"}), "full") == 1
    assert [r["id"] for r in reestr.read(tmpreg)] == ["T3S2.CARD", "T3S2.KL0", "T3S2.F12.full"]
    assert [r["scope"] for r in reestr.read(tmpreg)][2] == "full"


def test_registered_gate_refuses_unregistered_and_changed_state(tmpreg):
    st = S.state_dict({"trees": 100})
    with pytest.raises(SystemExit):
        S.registered("T100", st, "dev")
    S.register("T100", st)
    S.registered("T100", st, "dev")
    with pytest.raises(SystemExit):
        S.registered("T100", S.state_dict({"trees": 50}), "dev")
    with pytest.raises(SystemExit):
        S.registered("T100", S.state_dict({"trees": 100, "feat": "G5"}), "dev")


def test_keys_differ_between_states_and_stages():
    shas = {S.params_sha(k, S.state_dict({d: v}), "dev") for k, d, v in (("F12", "feat", "G12"), ("F8", "feat", "G8"), ("T100", "trees", 100), ("M250", "mcs", 250),
                                                                           ("H1", "hp", "common"), ("R2", "retr", 2))}
    assert len(shas) == 6
    st = S.state_dict({"retr": 2})
    assert S.params_sha("R2", st, "dev") != S.params_sha("R2", st, "full")


def test_spec_changes_are_applied_to_every_step():
    spec, names, R = S.spec_of(S.state_dict({"mcs": 250, "trees": 100, "hp": "common", "retr": 4, "feat": "G5"}))
    assert names == ["rv_pit", "rv_w", "rv_m", "rv_q", "jump"] and R == 4 and spec["hp"]["n_estimators"] == 100 and spec["hp"]["min_child_samples"] == 250
    assert set(spec["hp_by_year"]) == {str(y) for y in range(2017, 2027)}
    assert {e["min_child_samples"] for e in spec["hp_by_year"].values()} == {250}
    assert len({tuple(sorted(e.items())) for e in spec["hp_by_year"].values()}) == 1
