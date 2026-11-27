"""Самопроверка `--check-known`: известный ответ и подложенные ошибки на синтетике (файлов проекта не читает и не пишет)."""

from __future__ import annotations

import copy

from . import data, render

WORDS = ("ожидает запуска", "выполняется расчёт", "результат получен", "проводится проверка",
         "таргет достигнут", "проводится упрощение", "горизонт завершён", "модель завершена")  # блок Ж-312, разд. 10


def synth() -> tuple[list, list, list, dict]:
    m17: dict = {}
    for i, key in enumerate(sorted(set(data.CURRENT.values()) | {k for _, k in data.PRINTED.values()} | {"t1_k0"})):
        for h in data.HS:
            for w in ("full", "test2019"):
                m17[(key, h, w)] = (0.1 + 0.05 * i + 0.01 * h, 0.1123 + 0.05 * i + 0.01 * h)
    for h in data.HS:
        m17[("t4_f", h, "full")] = None  # у гибрида full нет
    m17[("t1_final", 1, "full")] = (0.4204, 0.4176)
    m17[("har_pr", 1, "full")] = (0.5233, 0.5241)
    m17[("t1_k0", 1, "full")] = (0.5233, 0.5241)
    tseli, statusy, ochered = [], [], []
    for m in data.MODELS:
        label, key = data.PRINTED[m]
        for h in data.HS:
            d1 = m17[(key, h, data.WINDOW[label])][1]
            tgt = "—" if m in ("GJR-GARCH", "LSTM", "GRU") else "0.480"
            tseli.append({"модель": m, "h": str(h), "диссертация": f"{round(d1, 3):.3f}", "окно диссертации": label,
                          "цель Ж-312": tgt, "источник": "синтетика"})
            st = "ожидает запуска" if m == "Гибрид" else "результат получен"
            statusy.append({"модель": m, "h": str(h), "статус": st, "статус проверки": "—", "простая версия": "—",
                            "ссылка на доказательство": "—", "источник": "синтетика"})
        ochered.append({"модель": m, "активные расчёты": "—", "задачи кодера": "задача", "следующий этап": "этап",
                        "поток": "вычислительный", "источник": "синтетика"})
    return tseli, statusy, ochered, m17


def _pick(rows: list, model: str, h: int | None = None) -> dict:
    return next(r for r in rows if r["модель"] == model and (h is None or r["h"] == str(h)))


def _known_answer(bad: list) -> None:
    t, s, o, m = synth()
    _pick(s, "HAR-J", 1).update({"статус": "таргет достигнут", "простая версия": "t1_k0"})
    lines, och, probs = data.assemble(t, s, o, m)
    doc = render.document(lines, och, "01.01.2026 00:00")
    want = "| HAR-J | h=1 | 0,524 (full D1) | 0,420 | 0,418 | 0,480 | 0,523 (t1_k0) | — | таргет достигнут |"
    if probs:
        bad.append(f"честные данные дали отказ: {probs}")
    if want not in doc.split("\n"):
        bad.append("известный ответ: строка HAR-J h=1 не совпала")
    if "| Гибрид | h=1 | 0,372 (full D1) | — | — | 0,480 | — | — | ожидает запуска |" not in doc.split("\n"):
        bad.append("известный ответ: у гибрида без full в текущем результате должен быть «—»")
    if data.STATUSES != WORDS:
        bad.append("статусы: восемь слов блока не совпали")
    t[0]["диссертация"] = "0.999"
    if render.normalize(doc) == render.normalize(render.document(*data.assemble(t, s, o, m)[:2], "01.01.2026 00:00")):
        bad.append("сверка не заметила подмену числа")
    other = render.document(lines, och, "31.12.2030 23:59")
    if render.normalize(doc) != render.normalize(other):
        bad.append("--check сравнивает строку времени")


def _mutants() -> list:
    def status(r, v):
        _pick(r[1], "HAR-J", 5)["статус"] = v

    def hybrid_result(r):
        for x in r[1]:
            if x["модель"] == "Гибрид":
                x["статус"] = "результат получен"

    return [
        ("статус вне восьми слов", lambda r: status(r, "почти готово"), "вне восьми слов"),
        ("нет строки TSELI", lambda r: r[0].remove(_pick(r[0], "GRU", 22)), "TSELI: нет строки GRU h=22"),
        ("нет строки STATUSY", lambda r: r[1].remove(_pick(r[1], "Гибрид", 1)), "STATUSY: нет строки Гибрид h=1"),
        ("нет модели в OCHERED", lambda r: r[2].remove(_pick(r[2], "LSTM")), "OCHERED: нет строки LSTM"),
        ("таргет при М17 > цели", lambda r: (_pick(r[1], "HAR-J", 1).update({"статус": "таргет достигнут"}),
                                             _pick(r[0], "HAR-J", 1).update({"цель Ж-312": "0.400"})), "> цели"),
        ("таргет без цели", lambda r: _pick(r[1], "GJR-GARCH", 1).update({"статус": "таргет достигнут"}), "без цели"),
        ("печатное число не из файла", lambda r: _pick(r[0], "XGBoost", 5).update({"диссертация": "0.525"}), "≠ D1"),
        ("неверное окно диссертации", lambda r: _pick(r[0], "GJR-GARCH", 1).update({"окно диссертации": "full D1"}), "окно"),
        ("неизвестная простая версия", lambda r: _pick(r[1], "HAR-J", 1).update({"простая версия": "nope"}), "простая версия"),
        ("результат без ряда", hybrid_result, "без текущего результата"),
        ("повтор строки OCHERED", lambda r: r[2].append(dict(_pick(r[2], "GRU"))), "повторная строка GRU"),
        ("поток не из двух", lambda r: _pick(r[2], "GRU").update({"поток": "фоновый"}), "поток"),
        ("повтор строки STATUSY", lambda r: r[1].append(dict(_pick(r[1], "GRU", 1))), "STATUSY: повторная строка GRU h=1"),
        ("цель не число", lambda r: _pick(r[0], "LightGBM", 1).update({"цель Ж-312": "abc"}), "не число"),
    ]


def run() -> int:
    bad: list = []
    _known_answer(bad)
    base = synth()
    if data.assemble(*base)[2]:
        bad.append(f"синтетика без ошибок дала отказ: {data.assemble(*base)[2]}")
    for name, mutate, needle in _mutants():
        t, s, o, m = copy.deepcopy(base)
        mutate((t, s, o))
        probs = data.assemble(t, s, o, m)[2]
        if not any(needle in p for p in probs):
            bad.append(f"мутант «{name}» не пойман (ждали «{needle}», получили {probs})")
    t, s, o, m = copy.deepcopy(base)
    _pick(s, "HAR-J", 1)["статус"] = "таргет достигнут"
    _pick(t, "HAR-J", 1)["цель Ж-312"] = "0.4204"  # М17 ровно равна цели — достигнуто, не отказ
    if data.assemble(t, s, o, m)[2]:
        bad.append("М17 = цели принято за отказ (отказ только при М17 > цели)")
    if bad:
        print("ОТКАЗ: " + "; ".join(bad))
        return 1
    print(f"известный ответ ок; мутантов поймано {len(_mutants())} из {len(_mutants())}")
    return 0
