"""Вывод `SVOD.md`: общая таблица и таблица управления работой (Ж-312, разд. 10)."""

from __future__ import annotations

from .data import DASH, HS, MODELS

TIME_PREFIX = "Время сборки:"

HEAD_GENERAL = ("Модель", "Горизонт", "Диссертация", "Текущий результат (М17, full 2017–2025)",
                "Текущий результат (D1, full; справочно, исходная агрегация)", "Цель Ж-312 (с М17)",
                "Простая версия (М17, full)", "Статус проверки", "Статус завершения")
HEAD_CONTROL = ("Модель", "h=1", "h=5", "h=22", "Активные расчёты", "Задачи кодера", "Следующий этап")


def fmt(x) -> str:
    return DASH if x is None else f"{x:.3f}".replace(".", ",")


def _row(cells) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def _table(head: tuple, rows: list) -> list:
    return [_row(head), "|" + "---|" * len(head)] + [_row(r) for r in rows]


def general(lines: list) -> list:
    rows = [(l.model, f"h={l.h}", f"{fmt(l.diss)} ({l.diss_label})", fmt(l.m17), fmt(l.d1), fmt(l.target),
             f"{fmt(l.simple)} ({l.simple_id})" if l.simple is not None else DASH, l.check, l.status) for l in lines]
    return _table(HEAD_GENERAL, rows)


def control(lines: list, och: dict) -> list:
    rows = []
    for m in MODELS:
        st = {l.h: l.status for l in lines if l.model == m}
        o = och[m]
        rows.append((m, st[1], st[5], st[22], o["активные расчёты"], o["задачи кодера"],
                     f"{o['следующий этап']} (поток: {o['поток']})"))
    return _table(HEAD_CONTROL, rows)


def document(lines: list, och: dict, stamp: str) -> str:
    out = ["# Сводные таблицы Ж-312, разд. 10 (общая и управления работой)", "",
           f"{TIME_PREFIX} {stamp} (`date`, момент `--write`)", "",
           "Источники: `docs/otchety/gl3v/SVOD/{TSELI,STATUSY,OCHERED}.csv` (правит дирижёр), "
           "`docs/otchety/gl3v/M17/M17_ALL.csv`. Сборка: `python3 -W ignore -m models_v2.gl3v.svod.build --write`.", "",
           "## Общая таблица", ""] + general(lines) + [
           "", "Пояснения:",
           "- «Диссертация» — печатное число с подписью окна: full D1 (среднее годовых pooled QLIKE) или тест 2019; "
           "сверено с `M17_ALL.csv` (D1, три знака).",
           "- «Текущий результат» — М17 (равновзвешенное среднее по 17 бумагам) на full 2017–2025; D1 — отдельным столбцом, "
           "справочно. Цель Ж-312 сравнивается только с М17; М17 и D1 не смешиваются.",
           "- «—» в текущем результате: ряда full нет. «Простая версия» — М17 full ряда, названного в `STATUSY.csv`.",
           "", "## Таблица управления работой", ""] + control(lines, och)
    return "\n".join(out) + "\n"


def normalize(text: str) -> str:
    """Для `--check`: строку времени сборки не сравниваем."""
    return "\n".join(l for l in text.split("\n") if not l.startswith(TIME_PREFIX))
