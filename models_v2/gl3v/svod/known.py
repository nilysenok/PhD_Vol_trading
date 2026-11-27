"""Самопроверка `--check-known`: известный ответ и подложенные ошибки на синтетике (файлов проекта не читает и не пишет)."""

from __future__ import annotations

import copy

from . import data, render
from .build import late

WORDS = ("ожидает запуска", "выполняется расчёт", "результат получен", "проводится проверка",
         "таргет достигнут", "проводится упрощение", "горизонт завершён", "модель завершена")  # блок Ж-312, разд. 10
EVID, FREEZE = "docs/x/EVID.md", "docs/x/GJR_FREEZE.json"
FILES = {EVID, FREEZE}


def _exists(rel: str) -> bool:
    return rel in FILES


def synth() -> tuple[list, list, list, dict]:
    """(TSELI, STATUSY, OCHERED, src): src = {"m17", "printed", "utab"}."""
    m17: dict = {}
    keys = set(data.CURRENT.values()) | set(data.CURRENT_H.values()) | {k for _, k, _ in data.REPRO.values()}
    for i, key in enumerate(sorted(keys)):
        for h in data.HS:
            for w in ("full", "test2019", "y2019"):
                x = 0.1 + 0.05 * i + 0.01 * h + {"full": 0.0, "test2019": 0.0007, "y2019": 0.0111}[w]  # окна различимы в таблице
                m17[(key, h, w)] = data.M(x, x + 0.0123, 1000, x + 0.01, "AAA")
    for h in data.HS:
        m17[("t4_f", h, "full")] = None  # у гибрида full нет
    m17[("t1_final", 1, "full")] = data.M(0.4204, 0.4176, 1000, 0.43, "AAA")
    m17[("har_pr", 1, "full")] = data.M(0.5233, 0.5241, 1000, 0.53, "AAA")
    m17[("S1", 1, "full")] = data.M(0.4211, 0.4184, 1000, 0.43, "AAA")
    printed, tseli, statusy, ochered = {}, [], [], []
    for m in data.MODELS:
        label, key, win = data.REPRO[m]
        tab, row = data.PRINT_CELL[m]
        for h in data.HS:
            printed[(tab, row, f"H={h}")] = round(m17[(key, h, win)].d1, 3)
            tgt = "—" if m in data.TEST19 else "0.480"
            tseli.append({"модель": m, "h": str(h), "окно диссертации": label, "цель Ж-312": tgt, "источник": "синтетика"})
            st = "ожидает запуска" if m == "Гибрид" else "результат получен"
            statusy.append({"модель": m, "h": str(h), "статус": st, "статус проверки": "—", "простая версия": "—",
                            "ссылка на доказательство": EVID if m != "Гибрид" else "—", "источник": "синтетика"})
        ochered.append({"модель": m, "активные расчёты": "—", "задачи кодера": "задача", "следующий этап": "этап",
                        "поток": "вычислительный", "источник": "синтетика"})
    return tseli, statusy, ochered, {"m17": m17, "printed": printed, "utab": {("S1", 1): (20, 0.4211)}}


def _pick(rows: list, model: str, h: int | None = None) -> dict:
    return next(r for r in rows if r["модель"] == model and (h is None or r["h"] == str(h)))


def _asm(t, s, o, src):
    return data.assemble(t, s, o, src, _exists)


def _known_answer(bad: list) -> None:
    t, s, o, src = synth()
    _pick(s, "HAR-J", 1).update({"статус": "таргет достигнут", "простая версия": "S1"})
    lines, och, probs = _asm(t, s, o, src)
    doc = render.document(lines, och, "01.01.2026 00:00")
    want = "| HAR-J | h=1 | 0,524 (full D1) | 0,524 (совпало с печатью) | — | 0,420 | 0,418 | 0,480 | 0,421 (S1, параметров 20) | — | таргет достигнут |"
    if probs:
        bad.append(f"честные данные дали отказ: {probs}")
    if want not in doc.split("\n"):
        bad.append("известный ответ: строка HAR-J h=1 не совпала")
    f, m = render.fmt, src["m17"]
    hyb = f(src["printed"][("3.7", "Гибридная", "H=1")])
    if f"| Гибрид | h=1 | {hyb} (full D1) | {hyb} (совпало с печатью) | — | — | — | 0,480 | — | — | ожидает запуска |" not in doc.split("\n"):
        bad.append("известный ответ: у гибрида без full в текущем результате должен быть «—»")
    gjr = next(x for x in doc.split("\n") if x.startswith("| GJR-GARCH | h=1 |"))
    pr = f(src["printed"][("3.6", "GJR-GARCH", "H=1")])
    want_g = f"| {pr} (тест 2019) | {pr} (совпало с печатью) | {f(m[('gjrz', 1, 'y2019')].m17)} | {f(m[('gjrz', 1, 'full')].m17)} | {f(m[('gjrz', 1, 'full')].d1)} | — |"
    if want_g not in gjr:
        bad.append(f"известный ответ: GJR — печать и воспроизведение тест 2019, текущий тест 2019 и full отдельными столбцами: {gjr}")
    if data.STATUSES != WORDS:
        bad.append("статусы: восемь слов блока не совпали")
    t[0]["окно диссертации"] = "full D1"
    if not _asm(t, s, o, src)[2]:
        bad.append("подмена окна диссертации не замечена")
    t, s, o, src = synth()
    src["printed"][("3.7", "LightGBM", "H=5")] = 0.821  # печать ≠ пересчёту: пометка, не отказ
    lines, _, probs = _asm(t, s, o, src)
    l5 = next(x for x in lines if x.model == "LightGBM" and x.h == 5)
    if probs or l5.repro_ok is not False or "не совпало с печатью" not in render.general([l5])[2]:
        bad.append(f"печать ≠ пересчёту должна давать пометку, а не отказ: {probs}")
    if render.fmt(l5.diss) != "0,821":
        bad.append("столбец «Диссертация» показывает не печатное число")
    och = _asm(t, s, o, src)[1]
    if render.normalize(render.document(lines, och, "31.12.2030 23:59")) != render.normalize(render.document(lines, och, "01.01.2026 00:00")):
        bad.append("--check сравнивает строку времени")
    if late({"a": 10.0, "b": 5.0, "c": 7.0}, 7.0) != ["a"] or late({"a": 7.0}, 7.0) or late({}, 7.0):
        bad.append("late: вход новее SVOD.md — отказ; равное время и пустой список — нет")


def _mutants() -> list:
    def status(r, v):
        _pick(r[1], "HAR-J", 5)["статус"] = v

    def finished(r, ev):
        _pick(r[1], "GJR-GARCH", 1).update({"статус": "модель завершена", "ссылка на доказательство": ev})

    def simple(r):
        _pick(r[1], "HAR-J", 1).update({"простая версия": "S1", "статус": "результат получен"})

    return [
        ("статус вне восьми слов", lambda r: status(r, "почти готово"), "вне восьми слов"),
        ("нет строки TSELI", lambda r: r[0].remove(_pick(r[0], "GRU", 22)), "TSELI: нет строки GRU h=22"),
        ("нет строки STATUSY", lambda r: r[1].remove(_pick(r[1], "Гибрид", 1)), "STATUSY: нет строки Гибрид h=1"),
        ("нет модели в OCHERED", lambda r: r[2].remove(_pick(r[2], "LSTM")), "OCHERED: нет строки LSTM"),
        ("таргет при М17 > цели", lambda r: (_pick(r[1], "HAR-J", 1).update({"статус": "таргет достигнут"}),
                                             _pick(r[0], "HAR-J", 1).update({"цель Ж-312": "0.400"})), "> цели"),
        ("таргет без цели", lambda r: _pick(r[1], "GJR-GARCH", 1).update({"статус": "таргет достигнут"}), "без цели"),
        ("нет печатного числа в TAB_CELLS", lambda r: r[3]["printed"].pop(("3.7", "XGBoost", "H=5")), "нет печатного числа"),
        ("неверное окно диссертации", lambda r: _pick(r[0], "GJR-GARCH", 1).update({"окно диссертации": "full D1"}), "окно"),
        ("неизвестная простая версия", lambda r: _pick(r[1], "HAR-J", 1).update({"простая версия": "nope"}), "простая версия"),
        ("простая версия ≠ U_TABLE", lambda r: (simple(r), r[3]["utab"].update({("S1", 1): (20, 0.4300)})), "≠"),
        ("простая версия не достигает цели", lambda r: (simple(r), _pick(r[0], "HAR-J", 1).update({"цель Ж-312": "0.410"})), "> цели"),
        ("результат без ряда", lambda r: [x.update({"статус": "результат получен"}) for x in r[1] if x["модель"] == "Гибрид"], "без текущего результата"),
        ("завершена без FREEZE", lambda r: finished(r, EVID), "без файла заморозки"),
        ("завершена, файла заморозки нет", lambda r: finished(r, "docs/x/NO_FREEZE.json"), "нет файла"),
        ("доказательство — несуществующий файл", lambda r: _pick(r[1], "LSTM", 1).update({"ссылка на доказательство": "docs/x/NO.md (ряд)"}), "нет файла"),
        ("повтор строки OCHERED", lambda r: r[2].append(dict(_pick(r[2], "GRU"))), "повторная строка GRU"),
        ("поток не из двух", lambda r: _pick(r[2], "GRU").update({"поток": "фоновый"}), "поток"),
        ("повтор строки STATUSY", lambda r: r[1].append(dict(_pick(r[1], "GRU", 1))), "STATUSY: повторная строка GRU h=1"),
        ("цель не число", lambda r: _pick(r[0], "LightGBM", 1).update({"цель Ж-312": "abc"}), "не число"),
        ("нет текущего ряда на 2019 у GJR", lambda r: r[3]["m17"].update({("gjrz", 1, "y2019"): None}), "тест 2019"),
    ]


def run() -> int:
    bad: list = []
    _known_answer(bad)
    base = synth()
    if _asm(*base)[2]:
        bad.append(f"синтетика без ошибок дала отказ: {_asm(*base)[2]}")
    for name, mutate, needle in _mutants():
        t, s, o, src = copy.deepcopy(base)
        mutate((t, s, o, src))
        probs = _asm(t, s, o, src)[2]
        if not any(needle in p for p in probs):
            bad.append(f"мутант «{name}» не пойман (ждали «{needle}», получили {probs})")
    t, s, o, src = copy.deepcopy(base)
    _pick(s, "HAR-J", 1)["статус"] = "таргет достигнут"
    _pick(t, "HAR-J", 1)["цель Ж-312"] = "0.4204"  # М17 ровно равна цели — достигнуто, не отказ
    if _asm(t, s, o, src)[2]:
        bad.append("М17 = цели принято за отказ (отказ только при М17 > цели)")
    t, s, o, src = copy.deepcopy(base)
    _pick(s, "GJR-GARCH", 1).update({"статус": "модель завершена", "ссылка на доказательство": FREEZE})
    if _asm(t, s, o, src)[2]:
        bad.append("«модель завершена» с существующим файлом заморозки принято за отказ")
    if bad:
        print("ОТКАЗ: " + "; ".join(bad))
        return 1
    print(f"известный ответ ок; мутантов поймано {len(_mutants())} из {len(_mutants())}")
    return 0
