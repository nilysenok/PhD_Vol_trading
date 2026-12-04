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
         "l6_stavka", "l6_stavka_rashozhdeniya", "l6_stavka_osnovnaya", "l7_svod", "l7_po_godam", "l7_parametry_sravnenie"]
MOZHNO_PUSTO = {"l6_stavka_rashozhdeniya"}  # пустая таблица — «ряд печати равен ключевой ставке на всех датах»
VHODY_SHA = VHODY + ["l6_vhody"]  # l6_vhody — хэши исходных входов (только ссылка и SHA-256 самого файла)


ZNAKOV = {0: "целого числа", 1: "одного знака", 2: "двух знаков", 3: "трёх знаков"}
KOLICHESTVO = {1: "один", 2: "два", 3: "три"}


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


def fmt_kratko(value, pct=False):
    """Без лишних нулей: 21 → «21», 8,5 → «8,5», «5.00» → «5»."""
    d = Decimal(str(value).strip())
    return fmt(value, 0 if d == d.to_integral_value() else 1, pct)


def fmt_stavka(value):
    """Ставка, % годовых: 21 → «21 %», 8,5 → «8,5 %»."""
    return fmt_kratko(value, True)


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


def sklon(n, odna, dve, mnogo):
    """Форма слова при числе n: 1 бумага, 2 бумаги, 5 бумаг, 21 бумага."""
    n = abs(int(n))
    if 11 <= n % 100 <= 14:
        return mnogo
    return odna if n % 10 == 1 else dve if 2 <= n % 10 <= 4 else mnogo


def chisl(n, odna, dve, mnogo):
    return f"{int(n)} {sklon(n, odna, dve, mnogo)}"


def komissiya(imya, fajl="l7_varianty.py"):
    """Комиссия из кода (доля → проценты, «0,40»): `imya = 0.0040` в scripts/diap/<fajl>; нет константы — Otkaz."""
    m = re.search(rf"^{imya}\s*=\s*([0-9.]+)", (Path(__file__).resolve().parent / fajl).read_text(encoding="utf-8"), re.M)
    if not m:
        raise Otkaz(f"в {fajl} нет константы {imya}")
    return fmt(Decimal(m[1]) * 100, 2)


def gody_perioda(dannye, period):
    """«2022–2025» — годы первой и последней даты периода из l7_svod."""
    a, b = stroka(dannye["l7_svod"], variant="V0", strategiya="S5", period=period)["diapazon"].split("..")
    return f"{a[:4]}–{b[:4]}"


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
        if not dannye[imya] and imya not in MOZHNO_PUSTO:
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


NAPECHATANO_V_FAJLE = {"sharpe_skhema_pechati": "sharpe", "dohodnost_pct": "ann_ret_pct", "ekspoziciya_pct": "exposure",
                       "sdelok_v_god": "trades_yr", "prosadka_pct": "max_dd_pct", "dolya_pribylnyh_dnej_pct": "win_rate",
                       "korrelyaciya": "korrelyaciya"}
OPREDELENIYA_V_SVODE = {"sdelok_v_god": "sdelok_v_god", "dolya_pribylnyh": "dolya_pribylnyh_dnej_pct"}


def proverit_napechatano(dannye, sravnit_s_fajlom=False):
    """Напечатанные числа одинаковы во всех таблицах (период 1 и 2 в l6_svod, l6_opredeleniya) и, по желанию, в
    napechatano_A.csv (читает a_obshchee.napechatano). Расхождение — Otkaz: одно напечатанное число в двух видах не показывается."""
    sv = {(r["period"], r["strategiya"], r["pokazatel"]): Decimal(r["napechatano"]) for r in dannye["l6_svod"]}
    for (p, s, k), v in sv.items():
        if p == "P2" and sv.get(("P1", s, k)) != v:
            raise Otkaz(f"напечатанное {s} {k}: в периодах 1 и 2 l6_svod разные числа")
    for r in dannye["l6_opredeleniya"]:
        for s in ("S5", "S6"):
            if Decimal(r[f"napechatano_{s}"]) != sv[("P1", s, OPREDELENIYA_V_SVODE[r["pokazatel"]])]:
                raise Otkaz(f"напечатанное {s} {r['pokazatel']}: l6_opredeleniya расходится с l6_svod")
    if sravnit_s_fajlom:
        import a_obshchee
        fajl = a_obshchee.napechatano()
        for (p, s, k), v in sv.items():
            if p == "P1" and abs(float(v) - fajl[(s, NAPECHATANO_V_FAJLE[k])][0]) > 1e-9:
                raise Otkaz(f"напечатанное {s} {k}: l6_svod расходится с napechatano_A.csv — пересоберите таблицы L6")


def chislo_bumag(dannye):
    """Число бумаг — строк S5 периода 1 в l6_po_tikeram."""
    return sum(1 for r in dannye["l6_po_tikeram"] if r["strategiya"] == "S5" and r["period"] == "P1")
