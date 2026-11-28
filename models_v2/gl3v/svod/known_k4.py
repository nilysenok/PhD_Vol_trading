"""Самопроверка четвёртого круга сводки (Р3-K-SV): манифесты FIX_h<h>.json, VERIFY_KAL3/T3H/R3_H1, таблицы гибрида T4. Синтетика, файлов проекта не читает."""

from __future__ import annotations

import copy

from . import data, frz, hyb, vrf

COMMIT = "0123456789abcdef0123456789abcdef01234567"
VERIFY = """# Проверка
| id ряда | h | КЛ | вердикт |
|---|---|---|---|
| `S1` | 1 | КЛ1 | воспроизведено |
| `Z9` | 1 | КЛ2 | не воспроизведено |

## Вердикты

| объект | вердикт |
|---|---|
| HAR-J h1: `S1` + КЛ1 (М17 dev и full) | **воспроизведено**: цель достигнута |
| Гибрид T4 h22: `t4_f` — множитель | **воспроизведено, с замечанием**: КЛ0 |
| Прочее без модели | воспроизведено |
"""


def _v(role, sid, kl="KL1", raw=0.42, cal=0.37, rec=False, **kw):
    d = {"model": "HAR-J", "role": role, "series_id": sid, "kl": kl, "n_inputs": 20.0, "m17_full_cal": round(cal, 4), "m17_full_raw": round(raw, 4),
         "recommended": rec, "numbers": {"m17_full": cal, "m17_full_raw": raw, "d1_full_raw": raw - 0.003}, "problems": []}
    return {**d, **kw}


def manifest(**kw) -> dict:
    vs = [_v("exact", "E", raw=0.43, cal=0.38), _v("simple", "S1", rec=True), _v("extra:справочно", "X", problems=["справка"], numbers={"m17_full": 0.4, "m17_full_raw": 0.42})]
    vs[2]["m17_full_cal"], vs[2]["m17_full_raw"] = 0.4, 0.42
    out = {"h": 1, "commit": COMMIT, "versions": [{**v, "model": m} for m in frz.MODELS_FIX for v in vs]}
    return {**out, **kw}


def _parse(d, probs=None):
    mans, pr = frz.parse_manifest(d, 1, "FIX_h1.json")
    (probs if probs is not None else []).extend(pr)
    return mans, pr


def _manifest(bad: list) -> None:
    mans, pr = _parse(manifest())
    man = mans.get("HAR-J")
    if pr or man is None or man.rec.sid != "S1":
        bad.append(f"манифест: честный не разобран: {pr}")
        return
    ok, no = frz.status(man, 0.40), frz.status(man, 0.30)
    if ok != f"зафиксирован, таргет достигнут (FIX_h1, коммит {COMMIT[:8]})" or "таргет" in no or "зафиксирован (FIX_h1" not in no:
        bad.append(f"манифест: статус: {ok!r} / {no!r}")
    if "таргет" in frz.status(man, None):
        bad.append("манифест: без цели «таргет достигнут» невозможен")
    raw_only = frz.status(man, 0.40)  # raw 0,42 > 0,40 ≥ cal 0,37: цель сравнивается с версией с калибровкой, не без
    if "таргет достигнут" not in raw_only:
        bad.append("манифест: цель сравнена с М17 без поправки")
    cell = frz._cell(man)
    if "простая, рекомендованная:" not in cell or "точная:" not in cell or "справочно:" not in cell or "FIX_h1.json" not in cell:
        bad.append(f"манифест: ячейка «Простая версия» без точной / простой / рекомендованной: {cell!r}")
    bads = {"нет коммита": lambda d: d.update(commit="abc"), "h": lambda d: d.update(h=5),
            "две рекомендованные": lambda d: d["versions"][0].update(recommended=True), "нет рекомендованной": lambda d: d["versions"][1].update(recommended=False),
            "замечания манифеста": lambda d: d["versions"][1].update(problems=["x"]), "numbers": lambda d: d["versions"][1]["numbers"].update(m17_full_raw=0.5),
            "нет поля": lambda d: d["versions"][1].pop("kl")}
    for name, mut in bads.items():
        d = manifest()
        mut(d)
        if not _parse(d)[1]:
            bad.append(f"манифест: мутант «{name}» не пойман")
    src = {"frz": {("HAR-J", 1): man}, "m17": {("S1", 1, "full"): data.M(0.5, 0.5, 9, 0.5, "A")}}
    probs: list = []
    frz.overrides("HAR-J", 1, 0.48, src, probs)
    if not any("M17_ALL" in p for p in probs):
        bad.append("манифест: М17 ≠ M17_ALL.csv не пойман")


def _verify(bad: list) -> None:
    idm = {("S1", 1): "HAR-J", ("Z9", 1): "XGBoost"}
    rows = vrf.parse_verify(VERIFY, "V", idm)
    note = vrf.verify_note
    got = [(r.model, r.h, r.what, r.verdict) for r in rows]
    want = [("HAR-J", 1, "S1 КЛ1", "воспроизведено"), ("XGBoost", 1, "Z9 КЛ2", "не воспроизведено"),
            ("HAR-J", 1, "HAR-J h1: S1 + КЛ1 (М17 dev и full)", "воспроизведено"), ("Гибрид", 22, "Гибрид T4 h22: t4_f — множитель", "воспроизведено, с замечанием")]
    if got != want:
        bad.append(f"VERIFY: разбор таблиц: {got}")
    old = ("abc", [("Q", "воспроизведено")])
    src = {"sverify": old, "verify": rows}
    if vrf.STALE in note(src, "HAR-J", 1, "S1") or "воспроизведено" not in note(src, "HAR-J", 1, "S1"):
        bad.append("VERIFY: «нет строки с этим рядом» не снята, где строка есть")
    if vrf.STALE not in note(src, "HAR-J", 1, "Q1"):
        bad.append("VERIFY: «нет строки» должна оставаться для ряда без строки")
    if vrf.STALE not in note({**src, "verify": [r for r in rows if r.model != "HAR-J"]}, "HAR-J", 1, "S1"):
        bad.append("VERIFY: строка чужой модели снимает «нет строки»")
    if "не воспроизведено" not in note(src, "XGBoost", 1, None):
        bad.append("VERIFY: вердикт «не воспроизведено» потерян")
    if vrf.parse_verify(VERIFY.replace("вердикт", "итог"), "V", idm):
        bad.append("VERIFY: таблица без колонки «вердикт» разобрана")


FULL5 = [{"series": "F", "m17_full": "0.61", "vs_goal_pct": "1.6667"}, {"series": "H", "m17_full": "0.61", "vs_goal_pct": "1.6667"}]
R1 = [{"name": "P1", "accepted": "False"}, {"name": "D1", "accepted": "True"}]


def _hyb(bad: list) -> None:
    pr: list = []
    h5 = hyb.parse(5, FULL5, R1[:1], [], "t", pr)
    ov = hyb.overrides(5, 0.60, {"hyb": {5: h5}}, pr)
    if pr or ov is None or ov.cur.m17 != 0.61 or "F ≡ H" not in ov.note or "0 из 1" not in ov.note or "не достигнута (+1,67 %)" not in ov.note or "> цели" not in ov.cal:
        bad.append(f"гибрид h5: известный ответ не получен: {pr} {ov}")
    h5x = hyb.parse(5, [FULL5[0], {**FULL5[1], "m17_full": "0.62"}], R1[:1], [], "t", [])
    if "F ≠ H" not in hyb.overrides(5, 0.60, {"hyb": {5: h5x}}, []).note:
        bad.append("гибрид: F ≠ H принят за F ≡ H")
    pr = []
    hyb.overrides(5, 0.50, {"hyb": {5: h5}}, pr)
    if not any("vs_goal_pct" in p for p in pr):
        bad.append("гибрид: цель T4 ≠ цели TSELI не поймана")
    pr = []
    h1 = hyb.parse(1, [{"series": "H", "m17_full": "0.37", "vs_goal_pct": "0"}], R1, [{"series": "F", "m17_dev": "0.2465"}, {"series": "B0", "m17_dev": "0.2509"}], "t", pr)
    ov = hyb.overrides(1, 0.30, {"hyb": {1: h1}}, pr)
    if pr or ov.cur is not None or "full не посчитан" not in ov.note or "1,75 % лучше" not in ov.note or "D1" not in ov.note or "H 0,3700" not in ov.note:
        bad.append(f"гибрид h1: известный ответ не получен: {pr} {ov}")
    pr = []
    hyb.parse(1, [{"series": "F", "m17_full": "0.3", "vs_goal_pct": "0"}], R1, [{"series": "F", "m17_dev": "1"}, {"series": "B0", "m17_dev": "1"}], "t", pr)
    if not any("устарел" in p for p in pr):
        bad.append("гибрид h1: появившаяся строка F на full не поймана")
    pr = []
    hyb.parse(5, FULL5[:1], R1, [], "t", pr)
    if not pr:
        bad.append("гибрид h5: нет строки H не поймана")
    _hyb_c4(bad)


C4TXT = ("## h = 1\n\n**Итог.** принята цепочка **D1**; М17 full шкалы О 0.3689; цель 0.300 **не достигнута** (+22.96 %).\n\n## h = 22\n\n"
         "**Итог.** **резерв = {res} (B0 = L, толкование (47))**: ступени не приняты; М17 full шкалы О 0.9280; цель 0.700 **не достигнута** (+32.57 %); "
         "сильнейшая из трёх моделей — HAR-J (0.9137), F против неё +1.57 %.\n")


def _hyb_c4(bad: list) -> None:
    """(67): резерв h22 — F цикла 4 (LightGBM 0,9280), а не сильнейшая модель на full (HAR-J 0,9137)."""
    pr: list = []
    h22 = hyb.parse_c4(C4TXT.replace("{res}", "LightGBM"), 22, pr)
    ov = h22 and hyb.overrides(22, 0.70, {"hyb": {22: h22._replace(n_r1=13)}}, pr)
    if pr or ov is None or ov.cur.m17 != 0.928 or "резерв = LightGBM" not in ov.note or "HAR-J" in ov.cal or "> цели" not in ov.cal or "(+32,57 %)" not in ov.note:
        bad.append(f"гибрид h22: резерв цикла 4 (LightGBM 0,9280) не получен: {pr} {ov}")
    pr = []
    if hyb.parse_c4(C4TXT.replace("{res}", "Неизвестная"), 22, pr) is not None or not any("не опознан" in p for p in pr):
        bad.append("гибрид h22: неопознанный резерв принят")
    pr = []
    if hyb.parse_c4(C4TXT, 5, pr) is not None or not pr:
        bad.append("гибрид: отсутствие раздела h в C4_FULL.md не поймано")


def _line(bad: list) -> None:
    from .known_k3 import _base
    t, s, o, src = _base()
    mans, _ = _parse(manifest())
    src["frz"] = {("HAR-J", 1): mans["HAR-J"]}
    src["verify"] = vrf.parse_verify(VERIFY, "V", {("S1", 1): "HAR-J"})
    src["m17"][("S1", 1, "full")] = data.M(0.42, 0.417, 1000, 0.43, "A")
    src["m17"][("E", 1, "full")] = data.M(0.43, 0.43, 1000, 0.43, "A")
    lines, _, probs = data.assemble(t, s, o, src, lambda rel: True)
    ln = next(x for x in lines if x.model == "HAR-J" and x.h == 1)
    if probs or not ln.shown.startswith("зафиксирован") or "рекомендованная" not in (ln.simple_cell or "") or "воспроизведено" not in ln.simple_check:
        bad.append(f"строка HAR-J h1: статус / ячейка простой версии / проверка из манифеста не прочитаны: {probs} {ln.shown!r}")
    if any(x.shown for x in lines if x.model != "HAR-J" or x.h != 1):
        bad.append("статус из манифеста попал в строки без манифеста")
    src2 = copy.deepcopy(src)
    src2["frz"] = {}
    if next(x for x in data.assemble(t, s, o, src2, lambda rel: True)[0] if x.model == "HAR-J" and x.h == 1).shown:
        bad.append("без манифеста статус завершения должен быть из STATUSY.csv")
    s2 = copy.deepcopy(s)
    next(r for r in s2 if r["модель"] == "Гибрид" and r["h"] == "1")["статус"] = data.PENDING
    if any("вне восьми слов" in p for p in data.assemble(t, s2, o, src, lambda rel: True)[2]):
        bad.append(f"статус «{data.PENDING}» отвергнут")


def check(bad: list) -> None:
    _manifest(bad)
    _verify(bad)
    _hyb(bad)
    _line(bad)
