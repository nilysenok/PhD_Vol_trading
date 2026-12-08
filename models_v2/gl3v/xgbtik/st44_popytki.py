"""Лист ЗК-Л3: счёт попыток по кругам 1–11 — из `POPYTKI.csv` (одна строка на пару «ступень, форма», впервые открытую на full и тесте 2019). Числа — только из файла; текст «что пробовалось» —
краткая справка по записям журнала (`ZHURNAL.md`: X-010, X-014, X-015, X-020, X-022, X-028, X-029, X-030), в сумму не входит. Сумма попыток — гейт: должна быть равна числу строк файла.

Сноска: в `PROSMOTRY.csv` лист ЗК-Л2 дописал шесть строк с номером 12 в поле `krug` — это не круг отбора, а запись о строках конца декабря 2025 (чтение А добавило их к уже открытым парам); в счёте попыток кругов 1–11
круга 12 нет."""
from __future__ import annotations

import datetime as dt
import io

from .st40_tabl import block
from .st44_src import Doc

WHAT = {
    1: "по тикерам: базовая Т1 (234 признака), 23 признака бумаги, окна, общий выбор точки сетки, опора из линейной HAR на малой сетке (Т13); отвергнуты скользящее окно, опора с коэффициентом 1, усреднение зёрен, рыночные признаки",
    2: "вариации вокруг Т13 на малой сетке (Т6-14: доли, нормы, скачок, порядки); лучшая без улучшения",
    3: "опора на компонентах дня t (Т12-15), доля скачка дня t в опоре (Т12-15й)",
    4: "состав опоры: доля отрицательной полудисперсии (Т12-16с), квартальная компонента (Т12-16к), RV индекса (Т12-16р)",
    5: "короткие лаги, пол для малых RV, всплеск объёма дня t в опоре (Т12-17)",
    6: "границы объёма, пол, отбор 12 признаков (Т12-18); справка опор без деревьев",
    7: "общие деревья 17 бумаг на h5 и h22, доли поправки 0,25–0,75, ансамбль, слои уровня, штраф на разбиение, монотонность, степенная опора и окно 5,5 года (Т19, Т20)",
    8: "опора из частей K14 (варианты П1, П2) и деревья на ней (Т25)",
    9: "опоры g и m, связи q и c, общие деревья с целевой функцией reg:gamma (Т26)",
    10: "логарифмическая связь, окно 62 месяца, опоры lp62*, прежняя опора st (Т27)",
    11: "правила У13: ограничение скачка, запрет поправки на выходных, доли 25–100 %, общие наклоны (Т28)",
}
HEAD = ("krug", "popytok", "nakopl", "stupenej", "form", "pervaya_popytka", "poslednyaya_popytka", "chto_probovalos")


def rounds(doc: Doc) -> list:
    """[(круг, попыток, нарастающий итог, ступеней, форм, первая и последняя дата открытия)] по кругам в порядке номеров; сумма равна числу строк файла."""
    rows = doc.rows("popytki")
    ids = [int(r["popytka"]) for r in rows]
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError("POPYTKI.csv: номера попыток не подряд")
    by: dict = {}
    for r in rows:
        by.setdefault(int(r["krug"]), []).append(r)
    if sorted(by) != sorted(WHAT):
        raise ValueError(f"POPYTKI.csv: круги {sorted(by)}, ожидались {sorted(WHAT)}")
    out, acc = [], 0
    for k in sorted(by):
        rs = by[k]
        acc += len(rs)
        ts = [dt.datetime.strptime(r["data_vremya"], "%d.%m.%Y %H:%M:%S") for r in rs]
        out.append((k, len(rs), acc, len({r["stupen"] for r in rs}), len({r["forma"] for r in rs}), min(ts).strftime("%d.%m.%Y %H:%M"), max(ts).strftime("%d.%m.%Y %H:%M")))
    if acc != len(rows):
        raise ValueError("сумма попыток по кругам не равна числу строк POPYTKI.csv")
    return out


PHRASE12 = "номер 12 в журнале просмотров — запись о строках конца декабря 2025, не круг отбора; кругов отбора 11"


def prosmotry_12(doc: Doc) -> list:
    """Строки `PROSMOTRY.csv` с номером 12 в поле `krug` — запись о строках конца декабря 2025, не круг отбора."""
    return [r for r in doc.rows("prosm") if int(r["krug"]) == 12]


def table(doc: Doc) -> str:
    rs = rounds(doc)
    rows = [[str(k), str(n), str(a), str(s), str(f)] for k, n, a, s, f, _, _ in rs] + [["всего", str(sum(x[1] for x in rs)), str(rs[-1][2]), "", ""]]
    return block(["круг", "попыток", "итого", "ступеней", "форм"], rows)


def footnote(doc: Doc) -> str:
    p = prosmotry_12(doc)
    return (f"Сноска: {PHRASE12}. В журнале просмотров `PROSMOTRY.csv` {len(p)} строк (запись листа ЗК-Л2, блок X-032 п. 4) стоят с номером 12 в поле `krug`: это не круг отбора, а запись о строках конца декабря 2025, "
            "которые чтение А добавило к уже открытым парам (новых пар нет). В счёте попыток по кругам — круги 1–11; круга 12 в нём нет, сумма попыток " + str(len(doc.rows("popytki"))) + " — число строк `POPYTKI.csv`.")


def what_list(doc: Doc) -> str:
    return "\n".join(f"- Круг {k}: {WHAT[k]} ({f.split()[0]} — {l.split()[0]})." for k, _, _, _, _, f, l in rounds(doc))


def csv_text(doc: Doc) -> str:
    buf = io.StringIO()
    buf.write("# POPYTKI_PO_KRUGAM.csv: попытки по кругам из POPYTKI.csv; сумма = число строк файла; круга 12 нет (строки с krug=12 в PROSMOTRY.csv — запись о конце декабря 2025, не круг отбора)\n")
    buf.write(";".join(HEAD) + "\n")
    for k, n, a, s, f, d1, d2 in rounds(doc):
        buf.write(";".join([str(k), str(n), str(a), str(s), str(f), d1, d2, WHAT[k]]) + "\n")
    return buf.getvalue()


def md(doc: Doc) -> str:
    return ("# Счёт попыток по кругам 1–11 (блок X-032, материалы приложения)\n\nИсточник: `docs/plany/xgb/tik/POPYTKI.csv` (одна строка — пара «ступень, форма», впервые открытая на full и тесте 2019). "
            f"Числа посчитаны кодом `st44_popytki`; «ступеней» и «форм» — число разных значений у попыток круга; даты — первая и последняя запись открытия круга.\n\n{table(doc)}\n\n"
            f"{what_list(doc)}\n\n{footnote(doc)}\n")
