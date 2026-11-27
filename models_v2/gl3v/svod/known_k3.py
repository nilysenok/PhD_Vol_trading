"""Самопроверка третьего круга сводки (Ж-313 п. 14; (29), (30), (32)): калибровка, FIX_READY, VERIFY_R3_SIMP, разделы. Синтетика, файлов проекта не читает."""

from __future__ import annotations

import copy

from . import data, ext, render, sections

FIX_OK = """# FIX_READY
## h = 1

| версия | ряд | входов | М17 без калибровки | цель | достигнута | вариант КЛ (выбор на dev) | М17 с калибровкой | достигнута |
|---|---|---|---|---|---|---|---|---|
| точная | `E` | 234 | 0,5000 | 0,480 | нет | KL1 | 0,4500 | да |
| простая | `S1` | 8 | 0,4211 | 0,480 | да | KL2 | 0,4000 | да |

## h = 5

| версия | ряд | входов | М17 без калибровки | цель | достигнута | вариант КЛ (выбор на dev) | М17 с калибровкой | достигнута |
|---|---|---|---|---|---|---|---|---|
| точная | `E5` | 234 | 0,9000 | 0,930 | да | KL0 | 0,9000 | да |

## Что нужно для заморозки

| h | версия | ряд | sha кода (12) |
|---|---|---|---|
| 1 | simple | `S1` | 123 |
"""
WAVES = "## Волна 3c (17:0x)\n### Р3-OLD — старый (`kodir`)\nПроцессов ≤ 9.\n## Волна 3d (17:3x)\n### Р3-NEW — новый лист (`kodir`, автор X)\nПроцессов ≤ 2.\n"


def _kal(m17: dict) -> dict:
    return {(k, h): ext.Cal("KL1", v.m17, v.m17 - 0.05) for (k, h, w), v in m17.items() if w == "full" and v is not None}


def _base():
    from .known import synth
    t, s, o, src = copy.deepcopy(synth())
    src["kal"] = _kal(src["m17"])
    return t, s, o, src


def _pick(rows, model, h):
    return next(r for r in rows if r["модель"] == model and r["h"] == str(h))


def _probs(t, s, o, src) -> list:
    return data.assemble(t, s, o, src, lambda rel: True)[2]


def _mutants() -> list:
    ok = "воспроизведено; VERIFY_KAL"
    reach = lambda r: _pick(r[1], "HAR-J", 1).update({"статус": "таргет достигнут", "статус проверки": ok})  # noqa: E731
    return [
        ("таргет при калиброванной > цели", lambda r: (reach(r), r[3]["kal"].update({("t1_final", 1): ext.Cal("KL1", 0.4204, 0.5)})), "> цели"),
        ("таргет на КЛ1 без VERIFY_KAL", lambda r: (reach(r), _pick(r[1], "HAR-J", 1).update({"статус проверки": "воспроизведено"})), "VERIFY_KAL"),
        ("KAL_OSN ≠ M17_ALL", lambda r: r[3]["kal"].update({("t1_final", 1): ext.Cal("KL1", 0.5, 0.4)}), "KAL_OSN"),
        ("нет строки калибровки", lambda r: r[3]["kal"].pop(("gru", 5)), "нет калиброванного"),
        ("FIX_READY: М17 ≠ M17_ALL", lambda r: r[3].update(fix={"HAR-J": {1: ext.Fix("S1", "8", 0.5, 0.4, "KL1")}}), "FIX_READY S1"),
        ("FIX_READY: калибровка ≠ KAL_OSN", lambda r: r[3].update(fix={"HAR-J": {1: ext.Fix("S1", "8", 0.4211, 0.3, "KL1")}}), "с калибровкой против KAL_OSN"),
    ]


def _kal3(bad: list) -> None:
    """(37): простая версия берёт выбранную КЛ из KAL3_OSN; перенесённая — только сноской. Мутант «перенесённая вместо выбранной» должен ловиться."""
    sel, ref = {("S1", 1): ext.Cal("KL1", 0.42, 0.37)}, {("S1", 1): ext.Cal("KL4", 0.42, 0.40)}
    old = {("S1", 1): ext.Cal("KL4", 0.42, 0.40)}  # KAL_OSN с перенесённой КЛ
    fx = {1: ext.Fix("S1", "8", 0.4211, 0.40, "KL4")}  # FIX_READY держит перенесённую
    want = "с КЛ1: 0,370 [справочно (КЛ перенесена) КЛ4: 0,400]"
    good = ext.simple_cell("w", None, fx, old, {}, 1, [], sel, ref)[0]
    if want not in good:
        bad.append(f"KAL3_OSN: FIX_READY: ждали {want!r}, получили {good!r}")
    base = ("S1", 0.4211, 8)
    b = ext.simple_cell("w", base, None, old, {}, 1, [], sel, ref)[0]
    m = ext.simple_cell("w", base, None, old, {}, 1, [], ref, sel)[0]  # мутант: роли выбора и справки поменяны
    if "с КЛ1: 0,370 [справочно (КЛ перенесена) КЛ4: 0,400]" not in b or b == m:
        bad.append(f"KAL3_OSN: мутант «перенесённая КЛ вместо выбранной» не пойман: {b!r} / {m!r}")
    if ext.simple_cell("w", base, None, old, {}, 1, [])[0] != "0,421 (S1, параметров 8); с КЛ4: 0,400":
        bad.append("без KAL3_OSN простая версия должна читаться по KAL_OSN")


def _known(bad: list) -> None:
    t, s, o, src = _base()
    _pick(s, "HAR-J", 1).update({"статус": "таргет достигнут", "статус проверки": "воспроизведено; VERIFY_KAL"})
    lines, _, probs = data.assemble(t, s, o, src, lambda rel: True)
    l1 = next(x for x in lines if x.model == "HAR-J" and x.h == 1)
    want = f"{ext.f3(src['kal'][('t1_final', 1)].m17)} (КЛ1) ≤ цели"
    if probs or l1.cal_cell != want:
        bad.append(f"известный ответ «С калибровкой»: {l1.cal_cell!r} вместо {want!r}; отказы {probs}")
    src["kal"][("t1_final", 1)] = ext.Cal("KL0", 0.4204, 0.4204)
    if "поправка не принята, КЛ0" not in data.assemble(t, s, o, src, lambda rel: True)[0][9].cal_cell:
        bad.append("КЛ0 должна читаться как «поправка не принята»")
    fx, pr = ext.parse_fix(FIX_OK, "x")
    if pr or set(fx) != {1} or fx[1] != ext.Fix("S1", "8", 0.4211, 0.4, "KL2"):
        bad.append(f"FIX_READY: строка «простая» h=1 разобрана неверно или таблица «Что нужно…» вошла: {fx} {pr}")
    for name, text, needle in (("нет столбца", FIX_OK.replace("М17 с калибровкой", "М17 с поправкой"), "нет столбца"), ("нет таблиц", "# пусто\n", "не разобран")):
        if not any(needle in p for p in ext.parse_fix(text, "x")[1]):
            bad.append(f"FIX_READY «{name}» не отвергнут")
    _kal3(bad)
    cell, sid = ext.simple_cell("w", None, "ждёт Р3-T1H2", {}, {}, 1, [])
    if "FIX_READY: ждёт Р3-T1H2" not in cell or sid is not None:
        bad.append(f"нет FIX_READY: ждали «ждёт <лист>», получили {cell!r}")
    rows = [("T2U.Kv.r2", "воспроизведено"), ("T2U.Kv", "не воспроизведено")]
    got = (ext.simple_check(("abc", rows), "T2U.Kv"), ext.simple_check(("abc", rows), "T2U.Kv.r2"), ext.simple_check(("abc", rows), "Z"))
    if "не воспроизведено" not in got[0] or "T2U.Kv.r2" in got[0] or "воспроизведено (" not in got[1] or "нет строки" not in got[2]:
        bad.append(f"VERIFY_R3_SIMP: ряды T2U.Kv и T2U.Kv.r2 перепутаны или нет отказа для чужого ряда: {got}")
    if ext.simple_check(ext.SIMPLE_WAIT, "S1") != "простая версия: ждёт Р3-V-SIMP" or ext.simple_check(None, "S1") != "":
        bad.append("VERIFY_R3_SIMP: нет файла — «ждёт Р3-V-SIMP»; источника нет вовсе — пусто")


def _sections(bad: list) -> None:
    t, s, o, src = _base()
    lines, och, _ = data.assemble(t, s, o, src, lambda rel: True)
    proc_a = ["## Процессы (снимок)", "", "| а |", "|---|", "| 1 |", ""]
    proc_b = ["## Процессы (снимок)", "", "Активных расчётов нет.", ""]
    a = render.document(lines, och, "t", None, "", ["## Окончательно закрыто", "", "x", ""] + proc_a)
    b = render.document(lines, och, "t", None, "", ["## Окончательно закрыто", "", "x", ""] + proc_b)
    c = render.document(lines, och, "t", None, "", ["## Окончательно закрыто", "", "y", ""] + proc_a)
    if render.normalize(a) != render.normalize(b) or render.normalize(a) == render.normalize(c):
        bad.append("--check: раздел «Процессы» не сравнивается, а прочие разделы сравниваются")
    done = [copy.copy(lines[0])]
    object.__setattr__(done[0], "status", "горизонт завершён")
    object.__setattr__(done[0], "evidence", "docs/x/GJR_FREEZE.json")
    if "GJR_FREEZE.json" not in "\n".join(sections.closed(done, [])) or "Ни одна ячейка не закрыта" not in "\n".join(sections.closed(lines, ["F.json"])):
        bad.append("«Окончательно закрыто»: ячейка со статусом завершения не показана или показана при отсутствии статусов")
    out, pr = sections.coders(WAVES, "k3.md", lambda f: False)
    txt = "\n".join(out)
    if pr or "Р3-NEW" not in txt or "Р3-OLD" in txt or "| 2 |" not in txt:
        bad.append(f"«Чем заняты кодеры»: берётся не последняя волна или не прочитано число процессов: {pr}")
    if not sections.coders("# нет волн\n", "k3.md", lambda f: False)[1]:
        bad.append("«Чем заняты кодеры»: файл без волн с листами не отвергнут")


def check(bad: list) -> None:
    _known(bad)
    _sections(bad)
    base = _base()
    if _probs(*base):
        bad.append(f"синтетика третьего круга без ошибок дала отказ: {_probs(*base)}")
    for name, mutate, needle in _mutants():
        r = copy.deepcopy(base)
        mutate(r)
        probs = _probs(*r)
        if not any(needle in p for p in probs):
            bad.append(f"мутант «{name}» не пойман (ждали «{needle}», получили {probs})")
