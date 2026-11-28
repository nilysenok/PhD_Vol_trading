"""T1S4 (G6, G7): каждая роль модели HAR-J в манифестах FIX содержит признак скачков (толкование (101); Ж-317 п. 2).
На текущем FIX h1 и h5 красный: роли `T1S2.R1` и `T1-U5-K6x0` — HAR-RV. После выпуска FIX по (101) метку xfail снять."""
from __future__ import annotations

import json

import pytest

from models_v2.gl3v.t1s4 import s4_spec as S

FIX = S.ROOT / "docs/otchety/gl3v/FIX"


def live(h: int) -> dict:
    return json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))


def man(*versions) -> dict:
    return {"versions": [{"model": "HAR-J", "series_id": s, "r4": {"roles": r}} for s, r in versions]}


@pytest.mark.parametrize("h", [1, 5])
@pytest.mark.xfail(strict=True, reason="до выпуска FIX по (101): простая и рекомендованная HAR-J на h1/h5 — HAR-RV без скачков")
def test_every_harj_role_in_fix_has_jump_feature(h):
    assert S.roles_without_jump({h: live(h)}) == []


def test_every_harj_role_in_fix_has_jump_feature_h22():
    """h22: все роли HAR-J (точная, простая, рекомендованная) — `T1-FULL-FINAL` с блоком скачков; счёта не нужно."""
    assert S.roles_without_jump({22: live(22)}) == []


def test_current_fix_h1_h5_violations_are_exactly_the_known_harrv_roles():
    """Красный на ожидаемых ролях, а не на случайных: HAR-RV с ролями simplest/recommended."""
    bad = S.roles_without_jump({1: live(1), 5: live(5)})
    if not bad:
        pytest.skip("FIX уже выпущен по (101): снять xfail в test_every_harj_role_in_fix_has_jump_feature")
    assert {(h, sid) for h, sid, _ in bad} == {(1, "T1S2.R1"), (5, "T1-U5-K6x0")}


def test_mutant_role_without_jump_is_caught():
    """Синтетический манифест: точная со скачками — чисто; простая роль на HAR-RV — нарушение; неизвестная спецификация — тоже."""
    assert S.roles_without_jump({1: man((S.FINAL_ID, ["exact"]))}) == []
    assert S.roles_without_jump({1: man((S.FINAL_ID, ["exact"]), ("T1S.S1", ["recommended"]))}) == [(1, "T1S.S1", ("recommended",))]
    assert S.roles_without_jump({1: man(("T1-UNKNOWN", ["simplest"]))}) == [(1, "T1-UNKNOWN", ("simplest",))]


def test_new_s4_versions_pass_and_extras_without_roles_are_not_roles():
    assert S.roles_without_jump({1: man(("T1S4.h1.Cj", ["simplest", "recommended"]), ("T1S4.h1.Z.C1R1F1", ["recommended"]))}) == []
    assert S.roles_without_jump({5: man(("T1S4.h5.Cjfe", ["recommended"]), ("T1S4.h5.Z.P1C1", ["simplest"]))}) == []
    assert S.roles_without_jump({1: man(("T1U.K6x0", []))}) == []  # extra без роли — контроль, не роль


def test_mutant_check_ignoring_jump_flag_is_caught(monkeypatch):
    monkeypatch.setattr(S, "has_jump", lambda regs: True)
    assert S.roles_without_jump({1: man(("T1S.S1", ["recommended"]))}) == []  # мутант пропускает HAR-RV
    monkeypatch.undo()
    assert S.roles_without_jump({1: man(("T1S.S1", ["recommended"]))}) != []
