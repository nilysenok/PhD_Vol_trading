"""L9a: формат чисел и текста отчёта владельцу, чтение входных таблиц, таблицы Markdown.

Числа форматируются через Decimal (округление «половина вверх» от строки CSV, без двоичной арифметики):
запятая, знак «−», проценты со знаком «%». Ничего не считается: значения берутся из таблиц как есть.
"""
import csv
import hashlib
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABL = ROOT / "docs/plany/diap/tables"
MINUS = "−"
NET = "нет данных"
MES = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
       "ноября", "декабря"]
VHODY = ["l6_svod", "l6_opredeleniya", "l6_fig41_sverka", "l6_po_tikeram", "l6_po_godam", "l6_spravochnye",
         "l7_svod", "l7_po_godam", "l7_parametry_sravnenie"]


class Otkaz(Exception):
    """Входной таблицы нет или в ней нет нужного: отчёт не собирается (код 2)."""


def fmt(value, nd, pct=False, sign=False):
    """Число из строки CSV: nd знаков, запятая, «−», по желанию « %» и «+»."""
    if value is None or str(value).strip() == "":
        return NET
    d = Decimal(str(value).strip()).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = format(abs(d), "f").replace(".", ",")
    znak = MINUS if d < 0 else ("+" if sign and d > 0 else "")
    return znak + s + (" %" if pct else "")


def fmt_kak_est(value, pct=False):
    """Напечатанное число — с теми знаками, что в тексте диссертации (1,8 остаётся 1,8)."""
    s = str(value).strip().replace("-", MINUS).replace(".", ",")
    return s + (" %" if pct else "")


def data_slovami(iso):
    g, m, d = iso.split("-")
    return f"{int(d)} {MES[int(m) - 1]} {g}"


def diapazon_slovami(diapazon):
    a, b = diapazon.split("..")
    return f"{data_slovami(a)} — {data_slovami(b)}"


def ochistit(text):
    """Текст причин из таблиц: даты — словами, десятичные точки — запятыми, П1/П2 — «период 1/2»."""
    def diap(m):
        return f"{int(m[1])} {MES[int(m[2]) - 1]} – {int(m[3])} {MES[int(m[4]) - 1]} {m[5]}"

    def odna(m):
        return f"{int(m[1])} {MES[int(m[2]) - 1]} {m[3]}"

    text = re.sub(r"(\d{2})\.(\d{2})–(\d{2})\.(\d{2})\.(\d{4})", diap, text)
    text = re.sub(r"(\d{2})\.(\d{2})\.(\d{4})", odna, text)
    text = re.sub(r"(\d+)\.(\d+)", r"\1,\2", text)
    return re.sub(r"П([12])", r"период \1", text)


def md_table(zagolovki, stroki):
    ek = lambda c: str(c).replace("|", "/").replace("\n", " ")  # noqa: E731
    out = ["| " + " | ".join(zagolovki) + " |", "|" + "---|" * len(zagolovki)]
    out += ["| " + " | ".join(ek(c) for c in s) + " |" for s in stroki]
    return out


def zagruzit(papka=None):
    """Все входные таблицы: имя → список строк (словари). Нет файла — Otkaz."""
    papka = Path(papka) if papka else TABL
    dannye = {}
    for imya in VHODY:
        f = papka / f"{imya}.csv"
        if not f.is_file():
            raise Otkaz(f"нет входной таблицы {f}")
        with f.open(newline="", encoding="utf-8") as fh:
            dannye[imya] = list(csv.DictReader(fh))
        if not dannye[imya]:
            raise Otkaz(f"входная таблица пуста: {f}")
    return dannye


def sha256(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def stroka(rows, **kluchi):
    """Единственная строка с заданными значениями полей; нет — Otkaz."""
    nayd = [r for r in rows if all(r.get(k) == v for k, v in kluchi.items())]
    if len(nayd) != 1:
        raise Otkaz(f"строк {len(nayd)} по условию {kluchi}")
    return nayd[0]
