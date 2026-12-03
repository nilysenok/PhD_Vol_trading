"""Р7-OTD10: разделы отчёта владельцу по Ж-323 п. 7 — итог по целям, задачи агентов и время, план, карта пунктов, глоссарий.

Числа берутся из файлов (манифесты FIX, `SVOD/TSELI.csv`, `OTD/AGENTY.csv`), в текст модуля не вписываются; нет файла агентов или плана — отказ до записи отчёта.
"""
from __future__ import annotations

import csv
import io
import re

from . import r11chk
from .render import Section
from .src import DASH, P, OtdError, Src, fmt, need, num
from .src import release as src_release
from .t1 import HS, roles

TSELI, AGENTY, PLAN = P + "SVOD/TSELI.csv", P + "OTD/AGENTY.csv", P + "OTD/PLAN.md"
MODELS = ("HAR-J", "XGBoost", "LightGBM", "Гибрид")
N_GOALS = 12  # 4 модели с целью Ж-312 × 3 горизонта
COLS_G = ["Модель", "h", "Версия", "Текущая М17 full", "Цель", "Отклонение от цели, % (плюс — хуже цели)", "Цель достигнута"]
AG_COLS = ["волна", "лист", "роль", "модель_агента", "задача", "итог", "время_мин"]
TITLE_RE = re.compile(r"^## Итог: целей достигнуто (\d+) из (\d+)$")


def release(src: Src) -> int:
    """Номер выпуска — из манифестов FIX; манифесты разных выпусков или без номера — отказ."""
    return src_release(src)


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


HJ_REL = 14  # с этого выпуска рядом с гибридом основная строка HAR-J — точная версия ((142), Ж-332)
HJ_NOTE = ("Рядом с гибридом основная строка HAR-J — точная версия (сильнейшая по М17 dev, (126)); простая (рекомендованная) идёт отдельной строкой «HAR-J (простая)», "
           "статус цели HAR-J считается по рекомендованной версии и стоит в её строке ((142)); у точной строки статус «—». Где точная и рекомендованная совпадают, строка одна и несёт статус.")


def harj_label(rec: dict) -> str:
    """Подпись отдельной строки рекомендованной HAR-J: «простая» по роли манифеста, иначе «рекомендованная»."""
    return "HAR-J (простая)" if rec["role"] == "simple" else "HAR-J (рекомендованная)"


def harj_rows(src: Src) -> dict:
    """h -> (точная, рекомендованная) версии HAR-J манифеста FIX."""
    out = {}
    for h in HS:
        r = roles(src.json(P + f"FIX/FIX_h{h}.json"), "HAR-J", h)
        if r["exact"] is None or r["rec"] is None:
            raise OtdError(f"HAR-J h={h}: в манифесте FIX нет точной или рекомендованной версии")
        out[h] = (r["exact"], r["rec"])
    return out


def goal_table(src: Src, rel: int) -> list:
    """Строки таблицы итога: до R14 — 12 строк; с R14 у HAR-J при разных точной и рекомендованной — две строки: точная («—» вместо статуса) и «HAR-J (простая)» со статусом."""
    rows = goal_rows(src)
    out = []
    hj = harj_rows(src) if rel >= HJ_REL else {}
    for m, h, sid, cur, g in rows:
        st = [fmt(cur), fmt(g, 3), f"{(cur / g - 1) * 100:+.1f}".replace(".", ","), "да" if cur <= g else "нет"]
        if m == "HAR-J" and h in hj and hj[h][0]["series_id"] != sid:
            ex = hj[h][0]
            out.append([m, str(h), ex["series_id"], fmt(float(ex["m17_full_cal"])), fmt(g, 3), DASH, DASH])
            out.append([harj_label(hj[h][1]), str(h), sid] + st)
        else:
            out.append([m, str(h), sid] + st)
    return out


def goals(src: Src, rel: int) -> Section:
    rows = goal_rows(src)
    if len(rows) != N_GOALS:
        raise OtdError(f"целей {len(rows)}, нужно {N_GOALS}")
    n = sum(1 for r in rows if r[3] <= r[4])
    out = goal_table(src, rel)
    note = (f"Текущая М17 — М17 full 2017–2025 рекомендованной версии выпуска FIX R{rel} с калибровкой (гибрид — канал блока `hybrid` манифеста: исследовательский, выбран после просмотра (114), первая цифра — потолок). "
            "Отклонение = (текущая / цель − 1) × 100 %: плюс — хуже цели, минус — лучше. Достигнута — текущая не выше цели по записи манифеста без округления; это точечная оценка, запас и значимость — разделы (г), (в2). "
            "Цель — `SVOD/TSELI.csv` (Ж-312). Одно определение «текущей» на весь отчёт; числа таблиц диссертации (`TAB_ITOG_*`, слайды) считаются иначе и называются в них по имени файла."
            + (" " + HJ_NOTE if rel >= HJ_REL else ""))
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


MAP11 = [("таблица цикла (Ж-324 п. 11): исходная и новая сложность, QLIKE до и после, значимость, вычислительные затраты, решение", "(ж), (з)"),
         ("исследования волны 8 вне выпуска (K1, K3, C13, C15)", "(и1), (и1б), (и2), (и3), (и4)"),
         ("значимость на 2022–2025 рядом с full, новое семейство, MDE окна, бутстрап (Ж-324 п. 8)", "(г)")]


MAP12 = [("изменения выпуска: версии, роли, М17 dev и full до и после; значимость гибрида h22 при смене базы", "(е), (е2), (е3)"),
         ("исследования после предыдущего выпуска (K1X, UPR9, CAL)", "(и5)")]


def where(rel: int = 10) -> Section:
    rows = [list(r) for r in MAP] + ([list(r) for r in MAP11] if rel >= 11 else []) + ([list(r) for r in MAP12] if rel >= 12 else [])
    return Section("Где в отчёте пункты Ж-323 п. 7", ["Пункт Ж-323 п. 7", "Раздел отчёта"], rows, key=1, tag="Карта",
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


GLOSS11 = [
    ("MDE", "Наименьший эффект (в % М17 базы), который тест различает на данном окне при заданной мощности (0,5 или 0,8); эффект ниже MDE при незначимости — недостаток мощности, а не отсутствие эффекта."),
    ("Кандидат на исключение / необходима", "Итог абляции гибрида: «необходима» — выключение компоненты не проходит критерий (42); «кандидат на исключение» — проходит, но упрощение выпускается только после независимого воспроизведения."),
    ("Вне выпуска", "Исследования волны 8 (K1, K3, C13, C15): их числа в итоге по целям, манифестах FIX и таблицах моделей не используются; статус независимой проверки — из реестра вердиктов."),
    ("Историческая стресс-проверка", "Окно февраль–апрель 2020: период изучен при выборе, поэтому это не отложенная выборка; число окна — справочное."),
]


def glossary(rel: int = 10) -> Section:
    return Section("Глоссарий", ["Термин", "Значение"], [list(r) for r in GLOSS] + ([list(r) for r in GLOSS11] if rel >= 11 else []), key=1, tag="Глоссарий")


def check_text(text: str) -> list:
    """Самосогласованность готового отчёта: «Итог» первый, N в заголовке = число «да» в таблице, «да/нет» согласовано с числами строки; список замечаний (пуст — верно)."""
    lines = text.split("\n")
    heads = [i for i, ln in enumerate(lines) if ln.startswith("## ")]
    if not heads or not TITLE_RE.match(lines[heads[0]]):
        return ["первый раздел отчёта — не «Итог: целей достигнуто N из M»"]
    n, tot = (int(x) for x in TITLE_RE.match(lines[heads[0]]).groups())
    end = heads[1] if len(heads) > 1 else len(lines)
    tab = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines[heads[0]:end] if ln.startswith("|") and not ln.startswith("|---")][1:]
    bad = harj_text_check(tab)
    tab = [r for r in tab if r[-1] != DASH]  # строка точной HAR-J (R14, (142)) статуса не несёт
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
    return bad + release_check(text) + r11chk.check(text)


def harj_text_check(tab: list) -> list:
    """Строка HAR-J без статуса («—») — точная версия ((142)): за ней обязана идти отдельная строка «HAR-J (…)» того же h с иной версией и со статусом."""
    bad = []
    for i, r in enumerate(tab):
        if r[-1] != DASH:
            continue
        nxt = tab[i + 1] if i + 1 < len(tab) else None
        if r[0] != "HAR-J" or nxt is None or not nxt[0].startswith("HAR-J (") or nxt[1] != r[1] or nxt[-1] not in ("да", "нет"):
            bad.append(f"{r[0]} h={r[1]}: строка без статуса не точная HAR-J или нет отдельной строки рекомендованной со статусом")
        elif nxt[2] == r[2]:
            bad.append(f"HAR-J h={r[1]}: точная и рекомендованная строки названы одной версией {r[2]}")
    return bad


def harj_check(src: Src, text: str, rel: int) -> list:
    """Источник против текста (R14, (142)): основная строка HAR-J итога — точная версия манифеста; рекомендованная — отдельной строкой, если отличается; иначе одна строка со статусом."""
    if rel < HJ_REL:
        return []
    lines = text.split("\n")
    heads = [i for i, ln in enumerate(lines) if ln.startswith("## ")]
    end = heads[1] if len(heads) > 1 else len(lines)
    tab = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines[heads[0]:end] if ln.startswith("|") and not ln.startswith("|---")][1:]
    bad = []
    for h, (ex, rc) in harj_rows(src).items():
        main = [r for r in tab if r[0] == "HAR-J" and r[1] == str(h)]
        if len(main) != 1 or main[0][2] != ex["series_id"]:
            bad.append(f"HAR-J h={h}: основная строка не точная версия {ex['series_id']}")
        other = [r for r in tab if r[0].startswith("HAR-J (") and r[1] == str(h)]
        if ex["series_id"] != rc["series_id"]:
            if len(other) != 1 or other[0][2] != rc["series_id"] or other[0][0] != harj_label(rc):
                bad.append(f"HAR-J h={h}: нет отдельной строки рекомендованной версии {rc['series_id']}")
        elif other:
            bad.append(f"HAR-J h={h}: лишняя строка при совпадении точной и рекомендованной")
    return bad


REL_HEAD = re.compile(r"^# Отчёт владельцу — выпуск FIX R(\d+)", re.M)
REL_LIT = re.compile(r"текущий FIX R(\d+)")


def release_check(text: str) -> list:
    """Номер выпуска в строках «текущий FIX R<n>» совпадает с номером в заголовке отчёта (номер берётся из манифеста, не литералом генератора)."""
    m = REL_HEAD.search(text)
    if m is None:
        return []
    return [f"«текущий FIX R{x}» при выпуске R{m.group(1)} в заголовке" for x in sorted(set(REL_LIT.findall(text))) if x != m.group(1)]


def release_mutant(text: str) -> str:
    """Подложенная ошибка: первая строка «текущий FIX R<n>» с номером прежнего выпуска."""
    m = REL_LIT.search(text)
    if m is None:
        return text
    return text[:m.start()] + f"текущий FIX R{int(m.group(1)) - 1}" + text[m.end():]
