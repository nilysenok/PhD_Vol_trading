"""Вывод `SVOD.md`: общая таблица и таблица управления работой (Ж-312, разд. 10; Р2-B)."""

from __future__ import annotations

import re

from .data import CALIB, DASH, HARC, HS, MODELS, TEST19

TIME_PREFIX = "Время сборки:"
ACTIVE = re.compile(r"⟦.*?⟧")  # «Активные расчёты» — снимок на момент `--write`; `--check` его не сравнивает (журнал живой, класс № 215)

HEAD_GENERAL = ("Модель", "Горизонт", "Диссертация (печатное число)", "Воспроизведение по сохранённым рядам (D1)",
                "Текущий результат: тест 2019 (М17)", "Текущий результат: full 2017–2025 (М17)",
                "Текущий результат: full (D1; справочно, исходная агрегация)", "С калибровкой (М17, full; основная по (30))",
                "Простая версия (М17, full; без / с калибровкой)", "Цель по М17 full ((32))", "Статус проверки", "Статус завершения")  # порядок — Ж-313 п. 14 (индексы и последний столбец читают старые тесты)
HEAD_S = ("Модель", "Горизонт", "Цель по М17 full", "S, % (рекомендованная версия, (42))")  # Р4-COV: S из `cov/cells.py`; отдельная таблица — старые тесты фиксируют столбцы общей
HEAD_CONTROL = ("Модель", "h=1", "h=5", "h=22", "Активные расчёты", "Задачи кодера", "Следующий этап")


def fmt(x) -> str:
    return DASH if x is None or x != x else f"{x:.3f}".replace(".", ",")


def _row(cells) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def _table(head: tuple, rows: list) -> list:
    return [_row(head), "|" + "---|" * len(head)] + [_row(r) for r in rows]


def _repro(l) -> str:
    if l.repro is None:
        return DASH
    if l.repro_note:
        return f"{fmt(l.repro)} ({l.repro_note})"
    return f"{fmt(l.repro)} ({'совпало с печатью' if l.repro_ok else 'не совпало с печатью: А1'})"


def _check(l) -> str:
    """Статус проверки + устойчивость: цель достигнута, но М17 без одной бумаги её превышает — пишем это в ячейку."""
    c = l.check + (f"; {l.simple_check}" if l.simple_check else "")
    if l.status == "таргет достигнут" and l.cal_sel != "KL0":
        c += "; устойчивость калиброванного ряда к исключению одной бумаги не считалась (М17 без бумаги есть только у некалиброванного)"
    elif l.status == "таргет достигнут" and l.cur is not None and l.target is not None and l.cur.loto_max > l.target:
        c += f"; неустойчиво: М17 без одной бумаги ({l.cur.loto_max_ticker}) {fmt(l.cur.loto_max)} > цели {fmt(l.target)}"
    return c


def s_table(lines: list, smap: dict | None = None) -> list:
    """Таблица S: `smap` — (модель, h) -> текст S (cov.cells); нет ключа или нет smap — «—»."""
    smap = smap or {}
    return _table(HEAD_S, [(l.model, l.h, fmt(l.target), smap.get((l.model, l.h), DASH)) for l in lines])  # h числом: строки с «| h=» — только общая таблица


def general(lines: list) -> list:
    rows = [(l.model, f"h={l.h}", DASH if l.diss_label == DASH else f"{fmt(l.diss)} ({l.diss_label})", _repro(l),
             fmt(l.cur_t19) if l.model in TEST19 else DASH, fmt(l.cur.m17) if l.cur else DASH, fmt(l.cur.d1) if l.cur else DASH, l.cal_cell or CALIB,
             l.simple_cell or (f"{fmt(l.simple)} ({l.simple_id}, параметров {l.simple_params})" if l.simple is not None else DASH), fmt(l.target), _check(l), l.shown or l.status)
            for l in lines]
    return _table(HEAD_GENERAL, rows)


def control(lines: list, och: dict, active: dict | None = None) -> list:
    """`active`: модель -> текст активных расчётов из `ZAPUSKI.csv` (None — журнала нет: «журнал не создан»)."""
    rows = []
    for m in MODELS:
        st = {l.h: l.shown or l.status for l in lines if l.model == m}
        o = och[m]
        act = "журнал не создан" if active is None else active.get(m, DASH)
        rows.append((m, st[1], st[5], st[22], f"⟦{act}⟧", o["задачи кодера"],
                     f"{o['следующий этап']} (поток: {o['поток']})"))
    return _table(HEAD_CONTROL, rows)


def _series_note(lines: list) -> str:
    cur = []
    for m in MODELS:
        ks = {l.h: l.cur_key for l in lines if l.model == m}
        cur.append(f"{m} — {ks[1]}" if len(set(ks.values())) == 1 else f"{m} — " + ", ".join(f"h={h}: {k}" for h, k in sorted(ks.items())))
    harc = [l.cur_key for l in lines if l.model == HARC]
    return "Ряды текущего результата в `M17_ALL.csv`: " + "; ".join(cur) + (f"; {HARC} h=5 — {harc[0]}" if harc else "") + "."


def _keys_note(lines: list) -> str:
    """Наборы ключей full у разных моделей одного h: если различаются — строка с числами (из M17_ALL.csv)."""
    bad = []
    for h in HS:
        n = {l.model: l.cur.n_rows for l in lines if l.h == h and l.cur and l.cur.n_rows >= 0}  # n_rows < 0 — число из таблиц T4 / манифеста, не из M17_ALL.csv
        if len(set(n.values())) > 1:
            top = max(set(n.values()), key=list(n.values()).count)
            bad.append(f"h={h}: " + ", ".join(f"{m} {v}" for m, v in n.items() if v != top) + f" (у остальных {top})")
    if not bad:
        return "- Наборы ключей full у всех моделей совпадают."
    return "- Наборы ключей full различаются (строк): " + "; ".join(bad) + ". Сравнение на общем наборе ключей — `M17.md`, разд. 6."


def document(lines: list, och: dict, stamp: str, active: dict | None = None, extra: str = "", sections: list | None = None, smap: dict | None = None,
             one: list | None = None) -> str:
    out = ["# Сводные таблицы Ж-312, разд. 10 (общая и управления работой)", "",
           f"{TIME_PREFIX} {stamp} (`date`, момент `--write`)", "",
           "Источники: `docs/otchety/gl3v/SVOD/{TSELI,STATUSY,OCHERED}.csv` (правит дирижёр), `docs/otchety/gl3v/M17/M17_ALL.csv`, "
           "`docs/otchety/gl3v/TAB/TAB_CELLS.csv` (печатные числа), `docs/otchety/gl3v/U/U_TABLE.csv` (простые версии), `docs/otchety/gl3v/KAL/KAL_OSN.csv` "
           "(калибровка), `docs/otchety/gl3v/{T1,T2,T3}/FIX/FIX_READY.md` и `docs/otchety/gl3v/VERIFY_R3_SIMP.md` (если есть), "
           "манифесты заморозки `docs/otchety/gl3v/FIX/FIX_h{1,5,22}.json`, проверки `docs/otchety/gl3v/VERIFY_{KAL3,T3H,R3_H1}.md`, "
           "блок `hybrid` тех же манифестов (канал гибрида действующего выпуска), `docs/otchety/gl3v/OTD/AGENTY.csv` (задачи агентов). "
           "Сборка: `python3 -W ignore -m models_v2.gl3v.svod.build --write`.", "",
           "## Общая таблица", ""] + general(lines) + [
           "", "## Превышение цели S (толкование (42))", ""] + s_table(lines, smap) + [""] + list(one or []) + [
           "", "Пояснения:",
           "- «Диссертация» — печатное число из `TAB_CELLS.csv` (таблица 3.7 — full D1 для HAR-J, XGBoost, LightGBM, гибрида; таблица 3.6 — тест 2019 для GJR, LSTM, GRU) "
           "с подписью окна. «Воспроизведение» — D1 сохранённого печатного ряда, три знака; при расхождении с печатью — пометка, число печати не заменяется (А1).",
           "- У GJR, LSTM, GRU окна «тест 2019» и «full» стоят отдельными столбцами и не смешиваются (толкование (20)); «тест 2019» текущего результата — год 2019 "
           "скользящего контроля.",
           "- «Текущий результат» — М17 (равновзвешенное среднее по 17 бумагам) на full 2017–2025; D1 — отдельным столбцом, справочно. Цель Ж-312 сравнивается только с М17; "
           "М17 и D1 не смешиваются.",
           "- «—» в текущем результате: ряда full нет. «Простая версия» — М17 full и число параметров из `U_TABLE.csv` (строка «наиболее простая, достигающая цели»), "
           "сверено с `M17_ALL.csv`.",
           f"- {_series_note(lines)}", _keys_note(lines),
           "- «С калибровкой» — основная спецификация по толкованию (30): ряд плюс калибровка, выбранная на dev (`KAL/KAL_OSN.csv`; «КЛ0» — поправка не принята); "
           "«≤ цели» / «> цели» — сравнение М17 full с целью. Некалиброванный ряд — столбец «Текущий результат», прежний вывод «критерий не пройден» не отменяется. "
           "«ждёт Р3-КАЛ» — если `KAL_OSN.csv` нет. «Простая версия» — из `FIX_READY.md` модели (если есть; иначе «ждёт <лист>») и `U_TABLE.csv`, с калибровкой после «;».",
           "- «Цель» — по М17 full (толкование (32)); D1 — отдельный столбец сопоставления, с целью не сравнивается. Статус «таргет достигнут» — только по (29) и (30): "
           "М17 full калиброванной основной ≤ цели, выбор на dev, регистрация до счёта, независимая проверка «воспроизведено» (для выбранной калибровки — `KAL/VERIFY_KAL.md`); "
           "«результат получен, ждёт проверки» — числа или калибровка независимо не проверены.",
           "- «Зафиксирован (FIX_h<h>, коммит …)» — манифест заморозки есть (толкование (28)); «таргет достигнут» — рекомендованная версия манифеста с калибровкой ≤ цели по М17 full. "
           "Это не «горизонт завершён»: завершение — по (28) после решения дирижёра. «Простая версия» при манифесте — версии из манифеста (точная / простая / рекомендованная). "
           "У LightGBM h=1 текущий результат — рекомендованная версия манифеста (в `M17_ALL.csv` её ряда нет). Гибрид — числа из блока `hybrid` манифеста FIX (М17 full на ключах FIX).",
           "- Строка «HAR-C (модификация HAR-J)» — отдельная (толкование (25)); статус HAR-J она не меняет.",
           "- HAR-J ((142)): в столбцах «Текущий результат» и «С калибровкой» стоит точная версия манифеста (основная строка рядом с гибридом), рекомендованная — отдельно в «Простая версия»; "
           "статус цели HAR-J считается по рекомендованной версии (столбец «Статус завершения») и стоит в её строке «HAR-J (простая)» таблицы «Одна клетка — одно число».",
           "- «Воспроизведение» у LSTM и GRU — «не воспроизведено: исходный запуск не найден…» (решение владельца 28.11: «Исправить обозначение «совпало» в последней сводке»); "
           "число строк — из `M7/NN_CLOSE.md`. Гибрид — принятая на dev ступень блока `hybrid` манифеста (канал и число — в таблицах выше; толкования (114), (118), (120)), "
           "строка называется по блоку `hybrid`; «резерва» по (47) нет; резерв HAR-C на h=5 — справочная строка в итоговой статистике, не достижение гибрида.",
           "- «S» — превышение цели по рекомендованной версии действующего FIX (толкования (42), (68)); полная главная таблица, восемь счётчиков и матрица готовности — "
           "`COVERAGE/TSELI_12.md`, `COVERAGE/DISSERTATION_COVERAGE.md`.", ""]
    out += list(sections or []) + ["## Таблица управления работой", ""] + control(lines, och, active)
    if extra:  # снимок журнала: в `--check` не сравнивается (строка с этим префиксом убирается в `normalize`)
        out.insert(out.index("## Окончательно закрыто" if sections else "## Таблица управления работой") - 1, f"- {extra}")
    return "\n".join(out) + "\n"


def normalize(text: str) -> str:
    """Для `--check`: строку времени сборки, раздел «Процессы» и снимок «Активные расчёты» (⟦…⟧, живой журнал) не сравниваем."""
    keep, skip = [], False
    for l in text.split("\n"):
        skip = l.startswith("## Процессы") or (skip and not l.startswith("## "))
        if not skip and not l.startswith(TIME_PREFIX) and not l.startswith("- Не привязанные к модели"):
            keep.append(l)
    return ACTIVE.sub("⟦⟧", "\n".join(keep))
