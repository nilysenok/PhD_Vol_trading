"""L9: формат чисел и текста отчёта владельцу, чтение входных таблиц, таблицы Markdown.

Числа форматируются через Decimal (округление «половина вверх» от строки CSV, без двоичной арифметики):
запятая, знак «−», проценты со знаком «%». Ничего не считается: значения берутся из таблиц как есть.
Таблицы хранят 6 знаков; отчёт округляет ОДИН раз из них (L10).
"""
import csv
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from l3_proverka import sha256  # noqa: E402,F401  (одно определение хэша — в l3_proverka)

ROOT = Path(__file__).resolve().parents[2]
TABL = ROOT / "docs/plany/diap/tables"
MINUS = "−"
NET = "нет данных"
MES = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
       "ноября", "декабря"]
VHODY = ["l6_svod", "l6_opredeleniya", "l6_fig41_sverka", "l6_po_tikeram", "l6_po_godam", "l6_spravochnye",
         "l6_stavka", "l7_svod", "l7_po_godam", "l7_parametry_sravnenie"]
VHODY_SHA = VHODY + ["l6_vhody"]  # l6_vhody — хэши исходных входов (только ссылка и SHA-256 самого файла)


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


def fmt_stavka(value):
    """Ставка, % годовых: 21 → «21 %», 8,5 → «8,5 %»."""
    d = Decimal(str(value).strip())
    return fmt(value, 0 if d == d.to_integral_value() else 1, True)


def znakov_v_pechati(value):
    """Число знаков после запятой у напечатанного числа («0.7» → 1, «1.28» → 2)."""
    s = str(value).strip()
    return len(s.split(".")[1]) if "." in s else 0


def data_slovami(iso):
    g, m, d = iso.split("-")
    return f"{int(d)} {MES[int(m) - 1]} {g}"


def diapazon_slovami(diapazon):
    a, b = diapazon.split("..")
    return f"{data_slovami(a)} — {data_slovami(b)}"


def ochistit(text):
    """Текст причин из таблиц: даты — словами, десятичные точки — запятыми, «−», П1/П2 — «период 1/2»."""
    def diap(m):
        return f"{int(m[1])} {MES[int(m[2]) - 1]} – {int(m[3])} {MES[int(m[4]) - 1]} {m[5]}"

    def odna(m):
        return f"{int(m[1])} {MES[int(m[2]) - 1]} {m[3]}"

    text = re.sub(r"(\d{2})\.(\d{2})–(\d{2})\.(\d{2})\.(\d{4})", diap, text)
    text = re.sub(r"(\d{2})\.(\d{2})\.(\d{4})", odna, text)
    text = re.sub(r"(\d+)\.(\d+)", r"\1,\2", text)
    text = re.sub(r"(?<![\w])-(?=\d)", MINUS, text)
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


def stroka(rows, **kluchi):
    """Единственная строка с заданными значениями полей; нет — Otkaz."""
    nayd = [r for r in rows if all(r.get(k) == v for k, v in kluchi.items())]
    if len(nayd) != 1:
        raise Otkaz(f"строк {len(nayd)} по условию {kluchi}")
    return nayd[0]


def period_iz_svoda(dannye, period):
    """Подпись периода словами — из диапазона в l7_svod."""
    return diapazon_slovami(stroka(dannye["l7_svod"], variant="V0", strategiya="S5", period=period)["diapazon"])


def stavki(dannye):
    """(последний отрезок ряда печати, последний отрезок хвоста) из l6_stavka; нет какого-то — Otkaz."""
    st = dannye["l6_stavka"]
    pech = [r for r in st if r["istochnik"].startswith("ряд печати")]
    hv = [r for r in st if not r["istochnik"].startswith("ряд печати")]
    if not pech or not hv:
        raise Otkaz("l6_stavka: нужны отрезки ряда печати и хвоста")
    return pech[-1], hv[-1]


def chislo_bumag(dannye):
    """Число бумаг — строк S5 периода 1 в l6_po_tikeram."""
    return sum(1 for r in dannye["l6_po_tikeram"] if r["strategiya"] == "S5" and r["period"] == "P1")
