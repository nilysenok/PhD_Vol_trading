"""Р7-OTD10: раздел (г) отчёта владельцу — значимость гибрида (окно full) и рядом окно 2022–2025 (толкование (127)); столбцы окна читаются по имени.

Источник — `STAT/R<выпуск>_ZNACH.csv` (`stat.r10_znach`). Столбцы с «2022» в заголовке берутся как есть; строки окна «2022…» — присоединяются по ключу (h, семейство, гипотеза, база);
нет ни столбцов, ни строк окна — «не посчитано», отчёт не падает.
"""
from __future__ import annotations

from .render import Section
from .src import P, OtdError, Src, num

BASE = ["h", "Семейство", "Гипотеза", "Канал гибрида", "База", "М17 гибрида", "М17 базы", "Δ, % (плюс — гибрид лучше)", "p (односторонний)", "p Холма", "m семейства", "Статус"]
FALLBACK = ["Δ 2022–2025, %", "p 2022–2025", "p Холма 2022–2025"]
PICK = ["Δ, % (плюс — гибрид лучше)", "p (односторонний)", "p Холма"]
NO = "не посчитано"
MARK = "Версия базы с наименьшей М17 на h"


def _key(r: dict) -> tuple:
    return r["h"], r["Семейство"], r["Гипотеза"], r["База"]


def section(src: Src, rel: int) -> Section:
    allrows = src.csv(P + f"STAT/R{rel}_ZNACH.csv")
    rows = [r for r in allrows if r["Окно"] == "full"]
    if not rows:
        raise OtdError(f"R{rel}_ZNACH.csv: нет строк окна full")
    ext = [c for c in allrows[0] if "2022" in c and c != "Окно"]
    win = {_key(r): r for r in allrows if "2022" in r["Окно"]}
    if ext:
        cols2, get = ext, lambda r: [r.get(c, NO) or NO for c in ext]
    elif win:
        cols2, get = FALLBACK, lambda r: [win[_key(r)][c] if _key(r) in win else NO for c in PICK]
    else:
        cols2, get = FALLBACK, lambda r: [NO] * len(FALLBACK)
    strong = {}
    for r in rows:  # наименьшая М17 базы на h среди основного и рекомендованного семейств (справочное — вне)
        v = num(r["М17 базы"])
        if v is not None and r["Семейство"].startswith(("точная", "рекомендованная")) and (r["h"] not in strong or v < strong[r["h"]]):
            strong[r["h"]] = v
    out = [[r[c] for c in BASE] + get(r) + ["да" if num(r["М17 базы"]) == strong.get(r["h"]) and r["Семейство"].startswith(("точная", "рекомендованная")) else ""]
           for r in sorted(rows, key=lambda r: (r["Семейство"], int(r["h"]), r["Гипотеза"]))]
    note = ("Основное семейство — точные версии, рекомендованные простые и справочные GJR / LSTM / GRU — отдельные семейства с отдельным Холмом (толкования (98), (121)). "
            f"Столбец «{MARK}» отмечает базу с наименьшей М17 full на горизонте среди основного и рекомендованного семейств: значимость против неё — то, что говорит о превосходстве над лучшей самостоятельной моделью; "
            "значимость против другой строки (например, против точной версии) этого не доказывает. "
            f"Окно 2022–2025 (толкование (127), вне окна выбора, не отложенная выборка): столбцы источника `STAT/R{rel}_ZNACH.csv` по имени, «{NO}» — столбцов в источнике нет. Статус — по принятому критерию (66), не по достижению цели.")
    return Section(f"(г) Значимость гибрида против самостоятельных моделей (окно full; DM, Холм по семейству; `STAT/R{rel}_ZNACH.md`)", BASE + cols2 + [MARK], out, key=3, tag="(г)", note=note)
