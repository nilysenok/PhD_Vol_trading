"""Начало OTCHET_TIK.md по блоку владельца X-019 (05.12.2026): узкие таблицы (строка md-таблицы не шире WIDTH знаков), оговорки про запас и выбор формы.

Дословно (X-019): «В отчёте: таблица шести чисел — цель, было, стало, отклонение; вторая картина — общая модель по всем бумагам; число попыток и просмотров full.
Таблицу давать узкой, не шире 60 знаков.» Правило остановки (толкование дирижёра): B = 0 — каждое из шести чисел не хуже цели.
«Было» — версия на момент блока X-019 (BYLO, записана в карточке до круга 6); «стало» — картина А из VYBOR.csv. Числа — только из метрик и целей; чисел руками нет.
Широкие таблицы отчёта (17 бумаг, годы, пары) остаются ниже и сюда не входят.
"""
from __future__ import annotations

from . import otchet_odnost as O
from .otchet_metrika import otkl
from .otchet_tablicy import HS, num, pc, pct

WIDTH = 60  # знаков в строке md-таблицы (слова владельца X-019)
BYLO = ("T12_17o", "T2p")  # версия на момент блока X-019 (картина А до круга 6)
WINS = (("full", "full"), ("test2019", "2019"))
SMALL = 0.01  # запас до цели меньше 1 % называется малым (класс B, 05.12.2026)
NO = "нет в csv"
RULE = ("Правило X-019 (слова владельца 05.12.2026): цель — каждое из шести чисел (М17 full и М17 2019 на h1, h5, h22) не хуже цели; остановка — B = 0, "
        "где B — наибольшее отклонение вверх от цели среди шести чисел; остановка «два круга без улучшения» отменена; карточки до счёта, отбор по dev.")


def table(head: list, rows: list) -> list:
    """Узкая md-таблица; строка шире WIDTH — ValueError (отчёт не собирается)."""
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    wide = [ln for ln in lines if len(ln) > WIDTH]
    if wide:
        raise ValueError(f"строка таблицы шире {WIDTH} знаков ({len(wide[0])}): {wide[0]}")
    return lines


def ver(r: dict) -> str:
    return f"{r['stupen']} · {r['forma']}"


def six_rows(rows: list, T: dict, was: dict | None = None) -> list:
    """Шесть строк (h1 full, h1 2019, …): число | цель | [было] | факт | откл. (факт к цели, %, со знаком). Строки `rows` — виды по горизонтам (`ff`, `f9`)."""
    by_h = {r["h"]: r for r in rows}
    out = []
    for h in HS:
        for w, name in WINS:
            fact = by_h[h]["ff" if w == "full" else "f9"]
            row = [f"h{h} {name}", num(T[(w, h)], 3)]
            if was is not None:
                row.append(NO if was.get((w, h)) is None else num(was[(w, h)]))
            out.append(row + [num(fact), f"{pct(otkl(fact, T[(w, h)]))} %"])
    return out


def six_table(pic: dict, cs: list, T: dict) -> list:
    """Таблица А: число | цель | было | стало | откл. — «было» — пара BYLO, «стало» — картина А."""
    old = next((c for c in cs if c.key == BYLO), None)
    return table(["число", "цель", "было", "стало", "откл."], six_rows(pic["rows"], T, {} if old is None else old.fact))  # пары нет — в «было» NO, столбец не пропадает


def general_table(pic: dict, T: dict) -> list:
    """Таблица общей модели по всем бумагам (основное окно): число | цель | факт | откл."""
    return table(["число", "цель", "факт", "откл."], six_rows(pic["rows"], T))


def counts_table(cnt: dict) -> list:
    return table(["показатель", "значение"], [["попыток / повторных просмотров full", f"{cnt['popytki']} / {cnt['prosm']}"]])


def head_lines(pics: dict, cs: list, T: dict, cnt: dict) -> list:
    """Начало раздела «Результат»: правило X-019, итог, узкие таблицы (шесть чисел картины А, общая модель), счётчик попыток и просмотров."""
    a, g = pics.get("A"), pics.get("obshchaya_osn")
    L = [RULE, ""]
    if a is None:
        return L + [f"Картина А: {NO} (нет открытых пар).", ""] + counts_table(cnt) + [""]
    old = next((c for c in cs if c.key == BYLO), None)
    was = "" if old is None else f"; было {BYLO[0]} · {BYLO[1]}: B = {pc(O.mera(O.vklady(old.fact, T)))} %"
    stop = O.r12(a["B"]) == 0
    L += [f"**Остановка по X-019: {'достигнута' if stop else 'не достигнута'}** — картина А, версия {ver(a['rows'][0])}: B = {pc(a['B'])} %{was}.", "",
          f"Шесть чисел: цель, было ({BYLO[0]} · {BYLO[1]}, версия на момент блока X-019), стало (картина А); откл. — стало к цели, минус — лучше цели.", ""]
    L += six_table(a, cs, T) + [""]
    if g is None:
        L += [f"Вторая картина — общая модель по всем бумагам: {NO}.", ""]
    else:
        vs = "; ".join(f"h{r['h']} — {r['stupen']}" for r in g["rows"])
        L += [f"Вторая картина — общая модель по всем бумагам (основное окно; {vs}); B = {pc(g['B'])} %; откл. — факт к цели, %.", ""] + general_table(g, T) + [""]
    return L + ["Попытки и просмотры full:", ""] + counts_table(cnt) + [""]


def margin_line(a: dict | None, T: dict) -> str:
    """Оговорка про запас до цели: h1 на 2019 и наименьший запас среди шести чисел (запас = цель / факт − 1 в процентах; минус — цель не достигнута)."""
    if a is None:
        return f"- Запас до цели: {NO}."
    by_h = {r["h"]: r for r in a["rows"]}
    fact = {(w, h): by_h[h]["ff" if w == "full" else "f9"] for h in HS for w, _ in WINS}
    room = {k: -otkl(v, T[k]) for k, v in fact.items()}
    k = (WINS[1][0], HS[0])
    low = min(room, key=room.get)
    small = "цель не достигнута" if room[k] < 0 else ("мал: меньше " + pc(SMALL) + " %" if room[k] < SMALL else "не мал")
    return (f"- Запас по h1 на 2019 до цели: {pct(room[k])} % (М17 2019 {num(fact[k])} при цели {num(T[k])}) — {small}; наименьший запас среди шести чисел — "
            f"h{low[1]} {dict(WINS)[low[0]]}: {pct(room[low])} %. Запас на новых данных не гарантирует: B — потолок, не оценка вне выборки.")
