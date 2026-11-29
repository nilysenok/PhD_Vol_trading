"""T1S4 (G6, G7): каждая роль модели HAR-J в манифестах FIX содержит признак скачков (толкование (101); Ж-317 п. 2).
FIX выпущен по (101) (R6): роли HAR-J h1/h5 — на версиях со скачками; прежний выпуск (архив) с ролями на HAR-RV проверкой ловится."""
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
def test_every_harj_role_in_fix_has_jump_feature(h):
    assert S.roles_without_jump({h: live(h)}) == []


def test_every_harj_role_in_fix_has_jump_feature_h22():
    """h22: все роли HAR-J (точная, простая, рекомендованная) — `T1-FULL-FINAL` с блоком скачков; счёта не нужно."""
    assert S.roles_without_jump({22: live(22)}) == []


def _arh(h: int, commit: str) -> dict:
    return json.loads((FIX / "arhiv" / f"FIX_h{h}_{commit[:8]}.json").read_text(encoding="utf-8"))


def prev_manifest(h: int) -> dict:
    """Выпуск до R6 (простая и рекомендованная HAR-J были HAR-RV). Цепочка по архиву без зашитых id: файл архива назван коммитом выпуска,
    который его заменил; действующий (R7) -> архив с его commit = R6 -> архив с commit R6 = выпуск до R6. R7 роли HAR-J не менял."""
    return _arh(h, _arh(h, live(h)["commit"])["commit"])


def test_previous_fix_h1_h5_violations_are_exactly_the_harrv_roles_and_live_has_none():
    """Проверка красная на прежнем выпуске ровно на тех ролях, которые держал HAR-RV (id берутся из архива, не зашиты), и чистая на действующем:
    выпуск по (101) переносит эти строки в контроль без ролей (мутант «роли остались на HAR-RV» = прежний выпуск)."""
    old = {h: prev_manifest(h) for h in (1, 5)}
    held = {(h, v["series_id"]) for h, d in old.items() for v in d["versions"] if v["model"] == "HAR-J" and set(v["r4"]["roles"]) & {"simplest", "recommended"}}
    bad = S.roles_without_jump(old)
    assert bad and {(h, sid) for h, sid, _ in bad} == held  # прежние роли HAR-J без скачков — ровно эти
    assert S.roles_without_jump({1: live(1), 5: live(5)}) == []
    assert S.roles_without_jump({h: _arh(h, live(h)["commit"]) for h in (1, 5)}) == []  # R6, заменённый R7, тоже чисто
    now = {(h, v["series_id"]): v for h in (1, 5) for v in live(h)["versions"]}
    assert all(now[k]["r4"]["roles"] == [] for k in held)  # строки сохранены, роли сняты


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
