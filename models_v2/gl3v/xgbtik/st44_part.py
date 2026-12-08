"""Лист ЗК-Л3: десять частей приложения `PRILOZHENIE.md` — таблицы из csv-источников (`st44_src.FILES`); чисел, вписанных руками, нет. Каждая часть — функция `(doc: Doc, L: dict) -> str`;
`L` — строки csv описания (`st40_res.load`). Блоки не шире 60 знаков. Опора версии — «логарифмическая HAR по панели 17 бумаг»; «K14» — только базовая HAR-J."""
from __future__ import annotations

import re

from .consts import HORIZONS
from .st40_res import t_dm, t_holm, t_period, t_period_k14
from .st40_src import num
from .st40_tabl import block, ru, sg
from .st44_popytki import footnote, prosmotry_12, table as pop_table, what_list
from .st44_src import Doc
from .st44_tri import OPORA, stroki_text, tri_text
from .st44_umol import md as umol_md
from .st44_vyh import dates_block, prose, year_block

TITLES = ("Обязательная таблица «K14, опора без деревьев, версия»", "Строки сравнения", "По годам 2017–2025", "По 17 бумагам", "Оба периода", "Оба чтения (А и Б)",
          "Счёт попыток по кругам 1–11", "Умолчания У1–У14", "Даты запрета поправки по выходным", "Тест Дибольда — Мариано")


def p1(doc: Doc, L: dict) -> str:
    return (f"«K14» — базовая HAR-J; «опора» — опора без деревьев ({OPORA}); «версия» — опора и деревья. Чтение А, пять окон, шаги с p (Ньюи — Уэст и тест проекта); полный состав — `zakrytie/TRI_STROKI.md`.\n\n{tri_text(L['tri'])}")


def p2(doc: Doc, L: dict) -> str:
    return ("Три строки сравнения блока X-032; пары (ступень, форма) названы под таблицами. Выбор — по dev (правило карточки круга 11) или условием строки; по full и 2019 не выбрано ничего; новых пар не открыто.\n\n"
            + stroki_text(L["stroki"], pairs=True))


def p3(doc: Doc, L: dict) -> str:
    out = []
    for h in HORIZONS:
        rs = [r for r in L["go"].values() if int(r["h"]) == h]
        rows = [[r["god"], r["n_rows"]] + [ru(num(r[k]), 4) for k in ("k14", "opora", "versiya")] + [sg(num(r["versiya_k14_pct"])), sg(num(r["opora_k14_pct"]))] for r in sorted(rs, key=lambda r: int(r["god"]))]
        out.append(f"h{h}:\n\n" + block(["год", "строк", "K14", "опора", "версия", "верс.,%", "опора,%"], rows))
    return "M17 по году даты прогноза (чтение А); «верс.,%» и «опора,%» — разность к K14 (отрицательная — лучше K14). Опора — без деревьев, в форме версии.\n\n" + "\n\n".join(out)


def p4(doc: Doc, L: dict) -> str:
    out = []
    for h in HORIZONS:
        rows = [[r["bumaga"]] + [ru(num(r[k]), 4) for k in ("full_versiya", "full_k14")] + [sg(num(r["full_pct"]))] + [ru(num(r[k]), 4) for k in ("t2019_versiya", "t2019_k14")] + [sg(num(r["t2019_pct"]))] for r in L["tk"][h]]
        out.append(f"h{h}:\n\n" + block(["бумага", "вер.full", "K14", "%", "вер.2019", "K14", "%"], rows))
    return "Средний QLIKE бумаги: версия и K14, full (чтение А) и тест 2019; «%» — разность версии к K14 (отрицательная — версия лучше).\n\n" + "\n\n".join(out)


def p5(doc: Doc, L: dict) -> str:
    return ("Два периода: 2017–2025 («до 2025») и до 03.02.2026 (якорь 2026: обучение на парах с целью до 01.01.2026). Версия зафиксирована до этих строк; строки 2026 года — новый просмотр, не выбор. Данные после 27.02.2026 не читались.\n\n"
            f"{t_period(L)}\n\n{t_period_k14(L)}")


def p6(doc: Doc, L: dict) -> str:
    tri = {(r["h"], r["ryad"], r["okno"]): r for r in L["tri"] if r["tip"] == "uroven"}
    rows = [[f"h{h}", x] + [ru(num(tri[(str(h), x, o)]["m17"]), 4) for o in ("full", "fullB")] + [sg(num(tri[(str(h), x, "fullB")]["m17"]) - num(tri[(str(h), x, "full")]["m17"]), 4)] for h in HORIZONS for x in ("K14", "опора", "версия")]
    note = re.search(r"\((\d+ / \d+ / \d+) на h1 / h5 / h22", prosmotry_12(doc)[0]["primechanie"])
    add = f" Чтение А добавляет к чтению Б строки конца декабря 2025 с целью в январе 2026: {note.group(1)} (h1 / h5 / h22)." if note else ""
    return (f"Чтение А (основное): строка относится к году даты прогноза 2017–2025, цель RV > 0. Чтение Б (прежнее определение пакета): цель не позже 31.12.2025.{add} Тест 2019 и dev от чтения не зависят.\n\n"
            + block(["h", "ряд", "А", "Б", "Б − А"], rows, left=2))


def p7(doc: Doc, L: dict) -> str:
    return f"Источник — `POPYTKI.csv`: одна строка на пару «ступень, форма», впервые открытую на full и тесте 2019.\n\n{pop_table(doc)}\n\n{what_list(doc)}\n\n{footnote(doc)}"


def p8(doc: Doc, L: dict) -> str:
    return umol_md(doc).split("\n\n", 1)[1]


def p9(doc: Doc, L: dict) -> str:
    vy = L["vy"]
    return f"{prose(vy)}\n\nСводка по годам (строк прогноза на горизонт; одинаково на h1, h5, h22):\n\n{year_block(vy)}\n\nВсе даты (число бумаг со строкой):\n\n{dates_block(vy)}"


def p10(doc: Doc, L: dict) -> str:
    return ("Тест Дибольда — Мариано проверяет, отличается ли средняя разность потерь двух прогнозов от нуля. Дневная разность d_t — сумма по бумагам даты (потеря версии − потеря K14), делённая на 17 и число наблюдений бумаги; "
            "сумма ряда равна разности M17. Отрицательная разность — версия лучше. p_NW — Ньюи — Уэст, p_пр — тест проекта, оба двусторонние. Окна: full А; без 2022; 2019 — общий прогон K14; "
            "2019 отд. — справка: отдельный прогон HAR-J на 2019 год; full Б — чтение Б.\n\n" + "\n\n".join(f"h{h}:\n\n{t_dm(L, h)}" for h in HORIZONS) + f"\n\nПоправка Холма по трём горизонтам:\n\n{t_holm(L)}")


PARTS = (p1, p2, p3, p4, p5, p6, p7, p8, p9, p10)
