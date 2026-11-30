"""Р7-OTD10: разделы отчёта владельцу по Ж-323 п. 7 — итог по целям, задачи агентов и время, план, карта пунктов, глоссарий.

Числа берутся из файлов (манифесты FIX, `SVOD/TSELI.csv`, `OTD/AGENTY.csv`), в текст модуля не вписываются; нет файла агентов или плана — отказ до записи отчёта.
"""
from __future__ import annotations

import csv
import io
import re

from .render import Section
from .src import P, OtdError, Src, fmt, need, num
from .t1 import HS, roles

TSELI, AGENTY, PLAN = P + "SVOD/TSELI.csv", P + "OTD/AGENTY.csv", P + "OTD/PLAN.md"
MODELS = ("HAR-J", "XGBoost", "LightGBM", "Гибрид")
N_GOALS = 12  # 4 модели с целью Ж-312 × 3 горизонта
COLS_G = ["Модель", "h", "Версия", "Текущая М17 full", "Цель", "Отклонение от цели, % (плюс — хуже цели)", "Цель достигнута"]
AG_COLS = ["волна", "лист", "роль", "модель_агента", "задача", "итог", "время_мин"]
TITLE_RE = re.compile(r"^## Итог: целей достигнуто (\d+) из (\d+)$")


def release(src: Src) -> int:
    """Номер выпуска — из манифестов FIX; манифесты разных выпусков или без номера — отказ."""
    rels = {h: src.json(P + f"FIX/FIX_h{h}.json").get("release") for h in HS}
    got = set(rels.values())
    if len(got) != 1 or not isinstance(next(iter(got)), int):
        raise OtdError(f"манифесты FIX разных выпусков или без номера выпуска: {rels}")
    return next(iter(got))


def goal_rows(src: Src) -> list:
    """(модель, h, id версии, текущая М17 full, цель) для 12 клеток; текущая — рекомендованная версия манифеста (гибрид — канал блока `hybrid`)."""
    tseli = src.csv(TSELI)
    fix = {h: src.json(P + f"FIX/FIX_h{h}.json") for h in HS}
    out = []
    for m in MODELS:
        for h in HS:
            g = num(need(tseli, "TSELI", модель=m, h=h)["цель Ж-312"])
            if g is None or g <= 0:
                raise OtdError(f"{m} h={h}: в SVOD/TSELI.csv нет числовой цели")
            if m == "Гибрид":
                hy = fix[h].get("hybrid")
                if hy is None:
                    raise OtdError(f"гибрид h={h}: в манифесте FIX нет блока hybrid")
                out.append((m, h, hy["id"], float(hy["numbers"]["m17_full"]), g))
            else:
                v = roles(fix[h], m, h)["rec"]
                if v is None:
                    raise OtdError(f"{m} h={h}: в манифесте FIX нет рекомендованной версии")
                out.append((m, h, v["series_id"], float(v["m17_full_cal"]), g))
    return out


def goals(src: Src, rel: int) -> Section:
    rows = goal_rows(src)
    if len(rows) != N_GOALS:
        raise OtdError(f"целей {len(rows)}, нужно {N_GOALS}")
    n = sum(1 for r in rows if r[3] <= r[4])
    out = [[m, str(h), sid, fmt(cur), fmt(g, 3), f"{(cur / g - 1) * 100:+.1f}".replace(".", ","), "да" if cur <= g else "нет"] for m, h, sid, cur, g in rows]
    note = (f"Текущая М17 — М17 full 2017–2025 рекомендованной версии выпуска FIX R{rel} с калибровкой (гибрид — канал блока `hybrid` манифеста: исследовательский, выбран после просмотра (114), первая цифра — потолок). "
            "Отклонение = (текущая / цель − 1) × 100 %: плюс — хуже цели, минус — лучше. Достигнута — текущая не выше цели по записи манифеста без округления; это точечная оценка, запас и значимость — разделы (г), (в2). "
            "Цель — `SVOD/TSELI.csv` (Ж-312). Одно определение «текущей» на весь отчёт; числа таблиц диссертации (`TAB_ITOG_*`, слайды) считаются иначе и называются в них по имени файла.")
    return Section(f"Итог: целей достигнуто {n} из {len(rows)}", COLS_G, out, note=note, key=2, tag="Итог")


def agents(src: Src) -> Section:
    """Задачи агентов и время — `OTD/AGENTY.csv` (пишет дирижёр); нет файла, лишние или нечисловые поля — отказ."""
    rows = list(csv.reader(io.StringIO(src.text(AGENTY))))
    if not rows or rows[0] != AG_COLS:
        raise OtdError(f"{AGENTY}: нужен заголовок {','.join(AG_COLS)}")
    body = [r for r in rows[1:] if any(c.strip() for c in r)]
    if not body:
        raise OtdError(f"{AGENTY}: нет ни одной строки")
    for i, r in enumerate(body, 2):
        t = num(r[6]) if len(r) == len(AG_COLS) else None
        if t is None or t < 0:
            raise OtdError(f"{AGENTY}: строка {i} не разбирается (нужно {len(AG_COLS)} полей, время_мин — число ≥ 0; запятая внутри ячейки — заключить ячейку в кавычки)")
    out = [r[:6] + [fmt(num(r[6]), 0)] for r in body]
    out.append(["", "Итого", "", "", f"листов: {len(body)}", "", fmt(sum(num(r[6]) for r in body), 0)])
    return Section("Задачи агентов и время", ["Волна", "Лист", "Роль", "Модель агента", "Задача", "Итог", "Время, мин"], out, key=2, tag="Агенты",
                   note="Список и время — журнал дирижёра `OTD/AGENTY.csv` (минуты работы агента). Время счёта самих моделей — таблица (б), столбцы «Время обучения» и «Время прогноза» с условиями измерения.")


def plan(src: Src) -> Section:
    t = src.text(PLAN).strip("\n")
    if not t.strip():
        raise OtdError(f"{PLAN} пуст")
    return Section("План следующего цикла", [], [], body=t, tag="План", note="Текст — `OTD/PLAN.md` как есть (пишет дирижёр).")


MAP = [("текущие и предыдущие значения М17", "(е), (а), Итог"), ("улучшение в процентах", "(е), (в), (в2)"), ("оставшееся отклонение от цели", "Итог"),
       ("статистическая значимость", "(г)"), ("сложность моделей", "(б)"), ("проверенные механизмы", "(в), (в2), (в3)"),
       ("результаты упрощения", "(б), (д)"), ("задачи каждого активного агента", "Задачи агентов и время"),
       ("продолжительность вычислений", "Задачи агентов и время, (б)"), ("план следующего цикла", "План следующего цикла")]


def where() -> Section:
    return Section("Где в отчёте пункты Ж-323 п. 7", ["Пункт Ж-323 п. 7", "Раздел отчёта"], [list(r) for r in MAP], key=1, tag="Карта",
                   note="Раздел — по началу его заголовка. Научный прогресс — отклонение от цели и значимость, а не число тестов, коммитов и документов (Ж-323 п. 7).")


GLOSS = [
    ("М17", "Среднее по 17 бумагам среднего по бумаге QLIKE (r − ln r − 1, r — отношение реализованной к прогнозу); меньше — лучше."),
    ("Точная / простая / рекомендованная", "Точная — наименьшая М17 dev среди версий, принятых процедурой (толкование (126)); простая — упрощённая версия, принятая по (42); рекомендованная — версия, которую называет манифест выпуска. «Текущая М17» отчёта — рекомендованная версия с калибровкой."),
    ("КЛ", "Слой калибровки прогноза: КЛ0 — без калибровки, КЛ1, КЛ2 и далее — выбранные варианты (правило (24)); М17 «с КЛ» и «без КЛ» всегда названы."),
    ("D1", "Агрегация печатных таблиц диссертации: потери пулом внутри года (не среднее по бумагам, как М17); числа D1 с М17 не сравниваются."),
    ("Шкалы О и С", "Шкала О — определение цели RV, общее для всех моделей и М17; шкала С — другое определение RV (основная сессия по барам M10), её числа с О не сопоставимы (толкование (48))."),
    ("dev / full / 2022–2025", "dev — окно выбора, даты t⁺ до конца 2021; full — 2017–2025 (на части строк совпадает с dev, просмотр); 2022–2025 — часть full вне окна выбора (толкование (127)). Отложенная выборка 2026 года не открывалась."),
    ("Потолок", "Первая цифра, не воспроизведённая финальным пайплайном из сырых данных; у гибрида каналы выбраны после просмотра (114), поэтому число — потолок, а не итог."),
    ("Знак процента", "Указан в заголовке столбца: в «Итоге» плюс — хуже цели; в (г) плюс — гибрид лучше; в (е) минус — лучше."),
]


def glossary() -> Section:
    return Section("Глоссарий", ["Термин", "Значение"], [list(r) for r in GLOSS], key=1, tag="Глоссарий")


def check_text(text: str) -> list:
    """Самосогласованность готового отчёта: «Итог» первый, N в заголовке = число «да» в таблице, «да/нет» согласовано с числами строки; список замечаний (пуст — верно)."""
    lines = text.split("\n")
    heads = [i for i, ln in enumerate(lines) if ln.startswith("## ")]
    if not heads or not TITLE_RE.match(lines[heads[0]]):
        return ["первый раздел отчёта — не «Итог: целей достигнуто N из M»"]
    n, tot = (int(x) for x in TITLE_RE.match(lines[heads[0]]).groups())
    end = heads[1] if len(heads) > 1 else len(lines)
    tab = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines[heads[0]:end] if ln.startswith("|") and not ln.startswith("|---")][1:]
    bad = []
    if len(tab) != tot or tot != N_GOALS:
        bad.append(f"в таблице итога {len(tab)} строк, в заголовке {tot}, нужно {N_GOALS}")
    if sum(1 for r in tab if r[-1] == "да") != n:
        bad.append(f"в заголовке «достигнуто {n}», а в таблице «да» у {sum(1 for r in tab if r[-1] == 'да')} строк")
    for r in tab:
        cur, g = num(r[3]), num(r[4])
        if cur is None or g is None or r[-1] not in ("да", "нет"):
            bad.append(f"{r[0]} h={r[1]}: строка итога не разбирается")
        elif (cur < g and r[-1] != "да") or (cur > g and r[-1] != "нет"):
            bad.append(f"{r[0]} h={r[1]}: текущая {r[3]} и цель {r[4]} не согласованы с «{r[-1]}»")
    return bad
