"""Лист Л15 (X-025): текст таблицы «опора без деревьев / итоговая версия / HAR-J» из готовых строк (чистые функции, ничего не читает).

Строка — словарь {h, kind, stupen, forma, full, t19}; kind: opora (справка без деревьев), versiya (итоговая версия горизонта), harj (базовая HAR-J К11.Jl15, forma и stupen — пусто),
sravn (строка сравнения, только h22). Числа — М17 QLIKE (меньше — лучше), четыре знака. Таблицы md — не шире 60 знаков.
"""
from __future__ import annotations

import csv
import io

HS = (1, 5, 22)
KINDS = ("opora", "versiya", "harj", "sravn")
LABEL = {"opora": "опора без деревьев", "versiya": "итоговая версия", "harj": "HAR-J K11.Jl15", "sravn": "строка сравнения"}
DASH = "—"
T19 = "тесте 2019"  # окно «2019» в тексте описания (в tabl_*.py чисел в строках быть не должно)
CSV_NAME = "OPORA_VERSIYA_HARJ.csv"
CSV_HEAD = ["stroka", "h", "stupen", "forma", "M17_full", "M17_2019"]
WIDTH = 60  # предел ширины строки таблицы md


def f4(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def pick(rows: list, kind: str, h: int):
    got = [r for r in rows if r["kind"] == kind and r["h"] == h]
    if len(got) > 1:
        raise ValueError(f"строк {kind} h{h}: {len(got)}")
    return got[0] if got else None


def md_table(head: list, body: list) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in body]
    if any(len(x) > WIDTH for x in lines):
        raise ValueError("таблица шире предела")
    return "\n".join(lines)


def value_table(rows: list, col: str) -> str:
    """Таблица одного окна (col = full | t19): строки kind, столбцы h1, h5, h22; нет строки — прочерк."""
    body = []
    for k in KINDS:
        if not any(r["kind"] == k for r in rows):
            continue
        label = LABEL[k]
        body.append([label] + [f4(pick(rows, k, h)[col]) if pick(rows, k, h) else DASH for h in HS])
    return md_table(["строка"] + [f"h{h}" for h in HS], body)


def versions_table(rows: list) -> str:
    """Версии (ступень · форма) по горизонтам: строка на горизонт, столбцы — опора, итог, сравнение."""
    ks = ("opora", "versiya", "sravn")
    body = [[f"h{h}"] + [f"{pick(rows, k, h)['stupen']} · {pick(rows, k, h)['forma']}" if pick(rows, k, h) else DASH for k in ks] for h in HS]
    return md_table(["h", "опора", "итог", "сравнение"], body)


def tables_block(rows: list) -> str:
    """Две таблицы (full и тест 2019) — вставка в описание модели."""
    return ("Таблица: М17 QLIKE на full (2017–2025, меньше — лучше).\n\n" + value_table(rows, "full") +
            "\n\nТаблица: М17 QLIKE на тесте 2019 (меньше — лучше).\n\n" + value_table(rows, "t19"))


def csv_text(rows: list) -> str:
    out = io.StringIO()
    w = csv.writer(out, delimiter=";", lineterminator="\n")
    w.writerow(CSV_HEAD)
    for k in KINDS:
        for h in HS:
            r = pick(rows, k, h)
            if r:
                w.writerow([LABEL[k], h, r["stupen"], r["forma"], f4(r["full"]), f4(r["t19"])])
    return out.getvalue()


def parse_csv(text: str) -> list:
    """Обратное к `csv_text` (числа — с четырьмя знаками, как записаны)."""
    inv = {v: k for k, v in LABEL.items()}
    return [{"h": int(r["h"]), "kind": inv[r["stroka"]], "stupen": r["stupen"], "forma": r["forma"], "full": float(r["M17_full"].replace(",", ".")),
             "t19": float(r["M17_2019"].replace(",", "."))} for r in csv.DictReader(io.StringIO(text), delimiter=";")]


def md_text(rows: list, status: str, source: str) -> str:
    return (f"# Опора без деревьев, итоговая версия и базовая HAR-J: М17 QLIKE по трём горизонтам\n\n{status}\n\n"
            f"Версии (ступень · форма):\n\n{versions_table(rows)}\n\n{tables_block(rows)}\n\n{source}\n")
