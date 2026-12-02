"""Таблица «Одна клетка — одно число» сводки (Р7-SVOD10): текущая, лучшая и печатная — три разные подписанные величины, версии и выпуск — из манифеста FIX.

Числа и статусы не считаются здесь: клетки — `cov/cells.py` (одно определение в `cov/cur.py`), статусы — `cov/status.py` (единственный источник статусов, `COVERAGE/STATUSY.csv`).
"""

from __future__ import annotations

import re

from ..cov import cells as C
from ..cov import cur as K
from ..cov import src
from ..cov import status as S
from .render import _row, _table

HEAD = ("Модель", "h", "Текущая М17 full (рекомендованная)", "Версия текущей", "Лучшая М17 full (точная)", "Версия лучшей", "Цель",
        "Цель достигнута (текущая ≤ цели)", "Статус (`COVERAGE/STATUSY.csv`)", "Печать диссертации (табл. 3.7, full D1; не М17)", "Выпуск FIX")
TITLE = "## Одна клетка — одно число (Р7-SVOD10)"


DASH = "—"
HJ_SIMPLE = "HAR-J (простая)"
HJ_STATUS = f"статус цели — в строке «{HJ_SIMPLE}» (по рекомендованной версии, (142))"


def split_harj(c: C.Cell) -> bool:
    """(142) Ж-332: у HAR-J, где точная и рекомендованная версии различаются, строк две (точная — основная; рекомендованная — отдельная, с пометкой)."""
    return c.model == "HAR-J" and c.best_label != c.rec_label


def harj_problems(tab: list, cells: list) -> list:
    """(142): основная строка HAR-J — точная версия (`best_label`); рекомендованная — отдельной строкой «HAR-J (простая)» со статусом, если версии различаются; иначе одна строка."""
    bad = []
    for c in (x for x in cells if x.model == "HAR-J"):
        main = [r for r in tab if r[0] == "HAR-J" and r[1] == c.h]
        simp = [r for r in tab if r[0] == HJ_SIMPLE and r[1] == c.h]
        if len(main) != 1 or main[0][3] != c.best_label:
            bad.append(f"HAR-J h={c.h}: основная строка не точная версия {c.best_label}")
        if c.best_label != c.rec_label and (len(simp) != 1 or simp[0][3] != c.rec_label or simp[0][7] not in ("да", "нет")):
            bad.append(f"HAR-J h={c.h}: нет отдельной строки рекомендованной версии со статусом")
        if c.best_label == c.rec_label and simp:
            bad.append(f"HAR-J h={c.h}: лишняя строка при совпадении версий")
    return bad


def _yes(c: C.Cell) -> str:
    return "да" if c.achieved else "нет"


def rows(cells: list, root=src.ROOT) -> list:
    """Строки таблицы: (модель, h) → поля HEAD; у гибрида текущая и лучшая — один канал блока `hybrid`."""
    st = {(r["модель"], int(r["h"])): r["статус"] for r in S.rows(cells, root)}
    out = []
    for c in cells:
        if split_harj(c):  # (142): рядом с гибридом основная строка HAR-J — точная; рекомендованная — отдельной строкой со статусом цели
            out.append([c.model, c.h, src.f4(c.best), c.best_label, src.f4(c.best), c.best_label, src.f4(c.target), DASH, HJ_STATUS, c.printed, f"R{c.release}"])
            out.append([HJ_SIMPLE, c.h, src.f4(c.rec), c.rec_label, src.f4(c.best), c.best_label, src.f4(c.target), _yes(c), st[(c.model, c.h)], DASH, f"R{c.release}"])
            continue
        out.append([c.model, c.h,src.f4(c.rec if c.model != "Гибрид" else c.best), c.rec_label, src.f4(c.best), c.best_label, src.f4(c.target), _yes(c),
                    st[(c.model, c.h)], c.printed, f"R{c.release}"])
    return out


def strongest(root=src.ROOT) -> list:
    """Клетки, где точная версия манифеста не сильнейшая по М17 dev среди принятых ((126)): заметка, не отказ."""
    return [K.strongest_note(o) and f"{o.model} h={o.h}: {K.strongest_note(o)}" for o in K.read(root).values() if not o.best_is_strongest]


NOT_REACHED = "не достигнут"


def contradictions(och: dict, cells: list) -> list:
    """Расхождения «горизонт не достигнут» в тексте очереди с правилом «достигнута = М17 full рекомендованной ≤ цели»: (модель, h, фрагмент).

    Читает столбец «Следующий этап» (`OCHERED.csv`, правит дирижёр); сам текст не меняет. Фрагмент — часть до `;`, где названы h и «не достигнут…».
    """
    by = {(c.model, c.h): c for c in cells}
    out = []
    for m, o in och.items():
        text = o["следующий этап"] if isinstance(o, dict) else str(o)
        for part in text.split(";"):
            at = part.find(NOT_REACHED)
            if at < 0:
                continue
            head = re.split(r"[.:)]", part[:at])[-1]  # только горизонты, названные в самой фразе перед «не достигнут…»
            for hm in re.finditer(r"h(\d+)\b", head):
                c = by.get((m, int(hm.group(1))))
                if c is not None and c.achieved and m != "Гибрид":
                    out.append((m, c.h, part.strip()[:140]))
    return out


def section(cells: list, och: dict, root=src.ROOT) -> list:
    """Раздел сводки: таблица, правило, заметки о сильнейшей версии и расхождения очереди со статусом цели."""
    rel = f"R{cells[0].release}"
    out = [TITLE, "",
           f"«Текущая» — М17 full рекомендованной версии, «лучшая» — точной версии манифеста FIX выпуска {rel}; версия и калибровка названы в соседнем столбце. "
           "Печать диссертации (табл. 3.7, full D1) — другая величина, с М17 не сравнивается; М17 на общих ключах семи рядов и D1 — в общей таблице выше и в `M17.md`. "
           "Правило цели: цель достигнута, если М17 full рекомендованной версии ≤ цели; единственный источник статусов — `COVERAGE/STATUSY.csv` "
           "(определения в `COVERAGE/STATUSY.md`), прежние слова «горизонт завершён» и «не достигнута» одной ячейки согласованы этим правилом. "
           "«Горизонт завершён, цель …» — технический статус (циклы исчерпаны, простота проверена), а не окончательное закрытие: раздел «Окончательно закрыто» остаётся пустым до отложенной проверки. "
           "У гибрида текущая и лучшая — один канал блока `hybrid` (шкала О, после просмотра, исследовательский; число — потолок до отложенной проверки). "
           f"Рядом с гибридом основная строка HAR-J — точная версия; рекомендованная идёт отдельной строкой «{HJ_SIMPLE}», статус цели HAR-J считается по ней и стоит в её строке ((142)); "
           "где версии совпадают, строка одна.", ""]
    tab = rows(cells, root)
    bad_hj = harj_problems(tab, cells)
    if bad_hj:
        raise SystemExit("ОТКАЗ: (142): " + "; ".join(bad_hj))
    out += _table(HEAD, tab) + [""]
    notes = [n for n in strongest(root) if n]
    out += (["Точная версия не сильнейшая по М17 dev ((126)); значимость гибрида посчитана против версии, названной в `COVERAGE/TSELI_12.md`:"] + [f"- {n}" for n in notes] + [""]) if notes else []
    bad = contradictions(och, cells)
    out += (["Расхождения очереди со статусом цели (текст `OCHERED.csv`, правит дирижёр; число и статус — по таблице выше):"] +
            [f"- {m} h={h}: «{t}» — цель достигнута по правилу" for m, h, t in bad] + [""]) if bad else ["Расхождений очереди со статусом цели нет.", ""]
    return out
