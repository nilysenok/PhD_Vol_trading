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


RED_R8_1 = pytest.mark.xfail(strict=True, reason="дефект кода: s4_spec.spec_of_series_id не знает T1S5.* (RED_R8.md № 1); снять метку после исправления")


@pytest.mark.parametrize("h", [pytest.param(1, marks=RED_R8_1), 5])
def test_every_harj_role_in_fix_has_jump_feature(h):
    assert S.roles_without_jump({h: live(h)}) == []


def test_t1s5_roles_of_live_fix_h1_have_jump_by_t1s5_own_spec():
    """R8: роли HAR-J h1 держит версия T1S5 (простая и рекомендованная). Нарушения (101) нет — скачок в её спецификации `t1s5.spec` есть (независимо от `t1s4.s4_spec`, который версии T1S5 не знает:
    красный `test_every_harj_role_in_fix_has_jump_feature[1]` — дефект проверяльщика роли, см. `FIX/RED_R8.md` № 1)."""
    from models_v2.gl3v.t1s5 import spec as S5

    held = [v["series_id"] for v in live(1)["versions"] if v["model"] == "HAR-J" and v["r4"]["roles"] and v["series_id"].startswith("T1S5.h1.")]
    assert held == ["T1S5.h1.Z.K1E1"]
    for sid in held:
        sp = S5.build(S5.comps_of(sid.removeprefix("T1S5.h1.")))
        assert S5.has_jump(sp.regs), sid
    assert not S5.has_jump(tuple(r for r in S5.BASE_REGS if not r.startswith("J")))  # контроль без скачка (HAR-RV) определяется


def test_every_harj_role_in_fix_has_jump_feature_h22():
    """h22: все роли HAR-J (точная, простая, рекомендованная) — `T1-FULL-FINAL` с блоком скачков; счёта не нужно."""
    assert S.roles_without_jump({22: live(22)}) == []


def _arh(h: int, commit: str) -> dict:
    return json.loads((FIX / "arhiv" / f"FIX_h{h}_{commit[:8]}.json").read_text(encoding="utf-8"))


def release_of(d: dict) -> int:
    return int(d.get("release") or 0)


def prev_manifest(h: int) -> dict:
    """Выпуск до R6 (простая и рекомендованная HAR-J были HAR-RV). Цепочка по архиву без зашитых id и без привязки к числу выпусков после R6: файл архива назван коммитом выпуска,
    который его заменил; идём от действующего выпуска (R8: -> R7 -> R6 -> выпуск до R6) до первого манифеста с `release` < 6 (в старых выпусках поля нет)."""
    d = live(h)
    while release_of(d) >= 6:
        d = _arh(h, d["commit"])
    return d


def r6_manifest(h: int) -> dict:
    """Выпуск R6 (роли HAR-J со скачками): первый манифест цепочки с `release` == 6."""
    d = live(h)
    while release_of(d) > 6:
        d = _arh(h, d["commit"])
    assert release_of(d) == 6, release_of(d)
    return d


@RED_R8_1
def test_previous_fix_h1_h5_violations_are_exactly_the_harrv_roles_and_live_has_none():
    """Проверка красная на прежнем выпуске ровно на тех ролях, которые держал HAR-RV (id берутся из архива, не зашиты), и чистая на действующем:
    выпуск по (101) переносит эти строки в контроль без ролей (мутант «роли остались на HAR-RV» = прежний выпуск)."""
    old = {h: prev_manifest(h) for h in (1, 5)}
    held = {(h, v["series_id"]) for h, d in old.items() for v in d["versions"] if v["model"] == "HAR-J" and set(v["r4"]["roles"]) & {"simplest", "recommended"}}
    bad = S.roles_without_jump(old)
    assert bad and {(h, sid) for h, sid, _ in bad} == held  # прежние роли HAR-J без скачков — ровно эти
    assert S.roles_without_jump({1: live(1), 5: live(5)}) == []
    assert S.roles_without_jump({h: r6_manifest(h) for h in (1, 5)}) == []  # R6 (после него роли HAR-J со скачками), тоже чисто
    assert all(release_of(prev_manifest(h)) < 6 for h in (1, 5))  # цепочка дошла до выпуска до R6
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
