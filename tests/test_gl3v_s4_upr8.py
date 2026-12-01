"""Р9-S4: `s4_spec.spec_of_series_id` знает версии UPR8 по их собственной спецификации (`upr8.lad.merged`); неизвестный id — KeyError."""
from __future__ import annotations

from dataclasses import replace

import pytest

from models_v2.gl3v.t1s4 import s4_spec as S


def test_upr8_n1_has_jump_and_het():
    regs, het = S.spec_of_series_id("UPR8.HJ22.N1")
    assert S.has_jump(regs) and het


def test_upr8_unknown_is_keyerror():
    for sid in ("UPR8.HJ22.NOPE", "UPR8.HJ99.N1", "UPR8.XX.N1"):
        with pytest.raises(KeyError):
            S.spec_of_series_id(sid)


def test_mutant_upr8_without_jump_is_not_valid(monkeypatch):
    from models_v2.gl3v.upr8 import lad as LAD

    monkeypatch.setattr(LAD, "merged", lambda cell, ks: replace(LAD.S.BASE[cell], jump=False))
    man = {"versions": [{"model": "HAR-J", "series_id": "UPR8.HJ22.N1", "r4": {"roles": ["x"]}}]}
    assert S.roles_without_jump({22: man}) == [(22, "UPR8.HJ22.N1", ("x",))]
    monkeypatch.undo()
    assert S.roles_without_jump({22: man}) == []
