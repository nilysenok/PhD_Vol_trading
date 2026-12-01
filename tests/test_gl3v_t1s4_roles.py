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


def test_s4_spec_knows_t1s5_versions_by_t1s5_own_spec_and_unknown_is_keyerror(monkeypatch):
    """Р7-T9: `spec_of_series_id` читает `T1S5.h1.<имя>` через `t1s5.spec` (регрессоры = `S5.build(comps_of)`), неизвестное имя — KeyError;
    мутант «все роли HAR-J без скачка» и мутант «T1S5 без регрессоров» ловятся (проверка не проходит тривиально)."""
    from models_v2.gl3v.t1s5 import spec as S5

    sid = "T1S5.h1.Z.K1E1"
    regs, het = S.spec_of_series_id(sid)
    sp = S5.build(S5.comps_of("Z.K1E1"))
    assert (regs, het) == (sp.regs, sp.het) and S.has_jump(regs) and "J0" in regs
    with pytest.raises(KeyError):
        S.spec_of_series_id("T1S5.h1.NOPE")
    with pytest.raises(KeyError):
        S.spec_of_series_id("T1S5.h5.Z.K1E1")  # T1S5 — только h1
    assert S.roles_without_jump({1: man((sid, ["simplest", "recommended"]))}) == []
    assert S.roles_without_jump({1: man(("T1S5.h1.NOPE", ["simplest"]))}) == [(1, "T1S5.h1.NOPE", ("simplest",))]  # неизвестное имя — нарушение, а не молчаливый пропуск
    monkeypatch.setattr(S, "has_jump", lambda regs: False)
    assert S.roles_without_jump({1: live(1)}) != []  # мутант: скачка нигде нет — живой FIX ловится


def test_t1s5_roles_of_live_fix_h1_have_jump_by_t1s5_own_spec():
    """Роли HAR-J h1 держит версия, выбранная манифестом (R8 — T1S5, R13 — UPR11); id берутся из манифеста, не зашиты. Нарушения (101) нет: у держателя роли скачок есть в спецификации,
    а все версии T1S5 манифеста (в том числе после снятия ролей) имеют скачок по собственной спецификации `t1s5.spec` (независимо от `t1s4.s4_spec`)."""
    from models_v2.gl3v.t1s5 import spec as S5

    vs = [v for v in live(1)["versions"] if v["model"] == "HAR-J"]
    holders = [v["series_id"] for v in vs if v["r4"]["roles"]]
    assert holders and S.roles_without_jump({1: live(1)}) == []
    for sid in holders:
        if sid.startswith("T1S5.h1."):
            assert S5.has_jump(S5.build(S5.comps_of(sid.removeprefix("T1S5.h1."))).regs), sid
        else:
            regs, _ = S.spec_of_series_id(sid)
            assert S.has_jump(regs), sid
    t1s5 = [v["series_id"] for v in vs if v["series_id"].startswith("T1S5.h1.")]
    assert t1s5
    for sid in t1s5:
        sp = S5.build(S5.comps_of(sid.removeprefix("T1S5.h1.")))
        assert S5.has_jump(sp.regs), sid
    assert not S5.has_jump(tuple(r for r in S5.BASE_REGS if not r.startswith("J")))  # контроль без скачка (HAR-RV) определяется


def test_every_harj_role_in_fix_has_jump_feature_h22():
    """h22: все роли HAR-J (точная, простая, рекомендованная) держат версию с блоком скачков; счёта не нужно.
    R12: роли держит `UPR8.HJ22.N1` (доля скачка); `s4_spec` знает версии UPR8 (исправлено, Р9-S4) — проверка по `s4_spec` без обхода."""
    assert S.roles_without_jump({22: live(22)}) == []
    held = [v["series_id"] for v in live(22)["versions"] if v["model"] == "HAR-J" and v["r4"]["roles"]]
    assert held and all(jump_by_own_spec(22, s) is True for s in held if s.startswith("UPR8.HJ22.")), held


def test_s4_spec_knows_upr8_versions_defect():
    assert S.roles_without_jump({22: live(22)}) == []


def test_mutant_upr8_without_jump_is_caught(monkeypatch):
    """Мутант: ступень UPR8 с `jump=False` (HAR-RV) — проверка по собственной спецификации листа отказывает."""
    from dataclasses import replace

    from models_v2.gl3v.upr8 import lad as LAD

    monkeypatch.setattr(LAD, "merged", lambda cell, ks: replace(LAD.S.BASE[cell], jump=False))
    with pytest.raises(AssertionError):
        jump_by_own_spec(22, "UPR8.HJ22.N1")
    monkeypatch.undo()
    assert jump_by_own_spec(22, "UPR8.HJ22.N1") is True
    with pytest.raises(AssertionError):
        jump_by_own_spec(22, "UPR8.HJ22.NOPE")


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


def jump_by_own_spec(h: int, sid: str) -> bool | None:
    """Скачки в версии HAR-J по спецификации ЕЁ листа (независимо от `t1s4.s4_spec`): T1S7 — `t1s7.spec.build(h, имя).jump`; T1c10 h22 — `T1/C10/decision.json` (J1a, J1b: столбец скачков «1»);
    T1c10 h5 — регрессоры `c10_spec.h5_spec(имя)` (есть `J0`). Неизвестный лист — None."""
    import re

    from models_v2.gl3v.t1c10 import c10_spec as C10
    from models_v2.gl3v.t1s7 import spec as S7

    if sid.startswith("T1S7.h"):
        m = re.fullmatch(r"T1S7\.h(\d+)\.(.+)", sid)
        return bool(m) and S7.build(int(m[1]), m[2]).jump is True
    if sid.startswith("T1c10."):
        name = sid.removeprefix("T1c10.")
        if h == 5:
            return S.has_jump(C10.h5_spec(name).regs)
        steps = json.loads((S.ROOT / "docs/otchety/gl3v/T1/C10/decision.json").read_text(encoding="utf-8"))["j1"]["steps"]
        return any(s["cand"] == name and str(s["jump"]) == "1" for s in steps)
    if sid.startswith("UPR8.HJ"):  # R12: версия UPR8 (Ж-323, «компонента скачков обязательна»): спецификация ступени — `upr8.lad.merged` (база клетки + изменения ступени), флаг `jump`
        from models_v2.gl3v.upr8 import lad as LAD

        m = re.fullmatch(r"UPR8\.(HJ(\d+))\.([A-Za-z0-9]+)", sid)
        assert m and int(m[2]) == h and m[3] in LAD.S.CAND[m[1]], sid  # неизвестная ступень — ошибка, не молчаливый пропуск
        sp = LAD.merged(m[1], [m[3]])
        assert sp.jump is True and sp.jt == ("share22" if h == 22 else "lnJ"), sid  # скачок есть и в нужной форме (доля скачка за 22 сессии на h22)
        return True
    return None


def test_r9_harj_roles_not_known_to_s4_have_jump_by_own_specs():
    """R9 (решения (123), (125) Б1): роли HAR-J h5 и h22 держат версии листов T1S7 и T1c10, которых `s4_spec.spec_of_series_id` не знает (см. RED_R9.md, Б-R9b-1).
    Здесь свойство (101) проверено по их собственным спецификациям: у каждой версии с ролью не-S4 листа скачки есть; остальные роли — прежней проверкой `S.roles_without_jump`."""
    unknown = []
    for h in (1, 5, 22):
        d = live(h)
        known = {"versions": [v for v in d["versions"] if jump_by_own_spec(h, v["series_id"]) is None]}
        assert S.roles_without_jump({h: known}) == [], h  # версии известных S4 листов — прежней проверкой
        for v in d["versions"]:
            if v["model"] == "HAR-J" and v["r4"]["roles"] and jump_by_own_spec(h, v["series_id"]) is not None:
                unknown.append((h, v["series_id"]))
                assert jump_by_own_spec(h, v["series_id"]) is True, (h, v["series_id"])
    assert unknown, "проверка ничего не охватила: у ролей HAR-J нет версий листов T1S7 / T1c10"
    # мутант: контроль HAR-RV листа T1S7 (jump = False) ловится; известный ответ — `CONTROL` без скачков
    from models_v2.gl3v.t1s7 import spec as S7

    assert S7.build(5, S7.CONTROL).jump is False


def test_mutant_check_ignoring_jump_flag_is_caught(monkeypatch):
    monkeypatch.setattr(S, "has_jump", lambda regs: True)
    assert S.roles_without_jump({1: man(("T1S.S1", ["recommended"]))}) == []  # мутант пропускает HAR-RV
    monkeypatch.undo()
    assert S.roles_without_jump({1: man(("T1S.S1", ["recommended"]))}) != []
