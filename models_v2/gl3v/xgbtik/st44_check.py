"""Лист ЗК-Л3: независимая сверка чисел приложения и описания с csv-источниками. `numbers(text, doc)` и `numbers_tri(text, doc)` НЕ пользуются сборщиком (`st44_part`, `st44_tri`, `st44_vyh`, `st44_popytki`):
csv читаются заново, числа форматируются здесь же; возвращают список «чего в тексте не нашлось». Пустой список — каждое проверенное число источника стоит в тексте так, как записано в источнике, а строки таблиц —
в своих строках (число из другой таблицы строку не заменит). Число, вписанное руками и расходящееся с источником, попадает в список (тест-мутант)."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from .st40_exact import fix
from .st44_src import FILES, Doc


def raw(path: Path, delim: str = ";") -> list:
    """Строки csv; середины четырёх знаков (пятый и шестой знаки «50») — по md-источнику (`st40_exact`): форматирование здесь по-прежнему своё."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter=delim))
    return fix({"TIKERY": "tikery", "STROKI_SRAVNENIYA": "stroki"}.get(Path(path).stem, ""), rows, path)


def fl(x: str) -> float:
    return float(str(x).replace(",", "."))


def c4(x: str) -> str:
    return f"{fl(x):.4f}".replace(".", ",")


def c6(x: str) -> str:
    return f"{fl(x):.6f}".replace(".", ",")


def s1(x: str, nd: int = 1) -> str:
    return f"{fl(x):+.{nd}f}".replace(".", ",")


def p4(x: str) -> str:
    return "<0,0001" if fl(x) < 1e-4 else c4(x)


WIN = {"full": "full А", "fullB": "full Б", "bez2022": "без 2022", "2019": "2019", "dev": "dev"}
STEP = {"опора": "K14>опора", "версия": "опора>версия"}


def finder(text: str, miss: list):
    def row(label: str, *cells: str) -> None:
        """Ячейки одной строки таблицы подряд (через пробелы)."""
        if not re.search(r"\s+".join(re.escape(c) for c in cells), text):
            miss.append(f"{label}: {' '.join(cells)!r}")
    return row


def numbers_tri(text: str, doc: Doc) -> list:
    """Таблицы «K14, опора без деревьев, версия» и «три строки сравнения» (есть и в описании, и в приложении)."""
    miss: list = []
    row = finder(text, miss)
    tri = raw(doc.path("tri"))
    for h in (1, 5, 22):
        for ryad in ("K14", "опора", "опора*", "версия"):
            lv = {r["okno"]: r for r in tri if r["tip"] == "uroven" and int(r["h"]) == h and r["ryad"] == ryad}
            if lv:
                row(f"TRI h{h} {ryad}", ryad, *[c4(lv[o]["m17"]) for o in WIN])
                if ryad != "K14":
                    row(f"TRI h{h} {ryad} к K14", ryad, *[s1(lv[o]["razn_pct"]) for o in WIN])
    for r in tri:
        if r["tip"] == "shag" and (r["ryad"], r["baza"]) in (("опора", "K14"), ("версия", "опора")) and r["okno"] != "dev":
            row(f"TRI шаг h{r['h']}", STEP[r["ryad"]], WIN[r["okno"]], s1(r["razn_pct"]), p4(r["p_nw"]), p4(r["p_proekt"]))
    for r in raw(doc.path("stroki")):
        row(f"STROKI {r['blok']} {r['stroka']}", f"h{r['h']}", *[c4(r[k]) for k in ("full_A", "full_B", "t2019", "dev")], f"{r['celi_vzyato']}/{r['celi_vsego']}")
    return miss


def numbers(text: str, doc: Doc) -> list:
    """Все десять частей приложения."""
    miss = numbers_tri(text, doc)
    row = finder(text, miss)
    for r in raw(doc.path("godam")):
        row(f"PO_GODAM h{r['h']} {r['god']}", r["god"], r["n_rows"], c4(r["k14"]), c4(r["opora"]), c4(r["versiya"]), s1(r["versiya_k14_pct"]), s1(r["opora_k14_pct"]))
    for r in raw(doc.path("tikery")):
        row(f"TIKERY h{r['h']} {r['bumaga']}", r["bumaga"], c4(r["full_versiya"]), c4(r["full_k14"]), s1(r["full_pct"]), c4(r["t2019_versiya"]), c4(r["t2019_k14"]), s1(r["t2019_pct"]))
    for r in raw(doc.path("period"), ","):
        if r["blok"] == "tsel_versii":
            row(f"PERIOD2 {r['chislo']}", c6(r["versiya_do2025"]), c6(r["versiya_do0302"]))
    for r in raw(doc.path("sravn")):
        row(f"SRAVNENIE h{r['h']} {r['okno']}", c4(r["m17_versiya"]), c4(r["m17_k14"]), s1(r["razn_pct"]), p4(r["p_nw"]), p4(r["p_proekt"]))
    for r in raw(doc.path("vyhod")):
        if r["tip"] == "data":
            row(f"VYHODNYE {r['data']}", r["data"], r["den"], str(int(float(r["bumag"]))))
    by: dict = {}
    for r in raw(doc.path("popytki")):
        by.setdefault(int(r["krug"]), []).append(r)
    acc = 0
    for k in sorted(by):
        acc += len(by[k])
        row(f"POPYTKI круг {k}", str(k), str(len(by[k])), str(acc), str(len({r["stupen"] for r in by[k]})), str(len({r["forma"] for r in by[k]})))
    if not re.search(rf"всего\s+{acc}\s+{acc}", text):
        miss.append(f"POPYTKI итог {acc}")
    return miss


def sources_ok(text: str, doc: Doc) -> list:
    """Источники, sha256 которых нет в шапке (журнал — только добавление, хэш не пишется)."""
    return [FILES[k] for k in FILES if k != "zhurnal" and doc.sha(k) not in text]
