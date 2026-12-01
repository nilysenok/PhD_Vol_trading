"""R13: `s4_spec.spec_of_series_id` знает версии UPR11 (ступени и сочетания); спецификация без скачков ловится `roles_without_jump`; неизвестный id — KeyError."""
from __future__ import annotations

from dataclasses import replace

import pytest

from models_v2.gl3v.t1s4 import s4_spec as S


@pytest.mark.parametrize("sid", ["UPR11.HJ1.R9", "UPR11.HJ5.C1"])
def test_upr11_has_jump(sid):
    regs, het = S.spec_of_series_id(sid)
    assert S.has_jump(regs) and het


def test_upr11_regs_come_from_spec():
    regs, _ = S.spec_of_series_id("UPR11.HJ1.DJ")
    assert regs == ("d", "J0")


def test_upr11_unknown_is_keyerror():
    for sid in ("UPR11.HJ1.NOPE", "UPR11.HJ99.R9", "UPR11.XX.R9"):
        with pytest.raises(KeyError):
            S.spec_of_series_id(sid)


def test_mutant_upr11_without_jump_is_caught(monkeypatch):
    from models_v2.gl3v.upr11 import spec as U11

    man = {"versions": [{"model": "HAR-J", "series_id": sid, "r4": {"roles": ["x"]}} for sid in ("UPR11.HJ1.R9", "UPR11.HJ5.C1")]}
    assert S.roles_without_jump({1: man}) == []
    monkeypatch.setattr(U11, "cfg_of", lambda cell, ks: replace(U11.BASE[cell], jump=False))
    assert [b[1] for b in S.roles_without_jump({1: man})] == ["UPR11.HJ1.R9", "UPR11.HJ5.C1"]
