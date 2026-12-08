"""Лист ЗК-Л4: четыре знака чисел `TIKERY.csv` и `STROKI_SRAVNENIYA.csv` — от точного значения.

Причина дефекта: csv пишут с шестью знаками (`%.6f`), а документы форматируют их до четырёх знаков. Значение, у которого пятый и шестой знаки «50» (0.372550), — ровно середина: точное число может быть
0,37254999 (→ 0,3725) или 0,37255019 (→ 0,3726), а из шести знаков это не видно. Двойное округление (точное → 6 знаков → 4 знака) даёт 0,3725 вместо 0,3726. Точное значение лежит только в построителях
(`st37_tabl`, `st42_*`), а их csv не менялись; здесь середина разрешается по md-документу того же построителя (`TIKERY.md`, `STROKI_SRAVNENIYA.md`) — он округлён от точного значения.
`fix` сдвигает строку на 1e-7 в сторону, которую показал источник: шесть знаков значения прежние, четыре — верные; остальные ячейки не трогаются. Нет md рядом с csv (копия для теста) — строки не меняются."""
from __future__ import annotations

import re
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

COLS = {"tikery": ("full_versiya", "full_k14", "t2019_versiya", "t2019_k14"), "stroki": ("full_A", "full_B", "t2019", "dev")}
TIE = re.compile(r"^-?\d+\.\d{4}50$")
N4, STEP = Decimal("0.0001"), Decimal("0.0000001")
BLOK = {"0": "0", "а": "a", "б": "b", "в": "v"}


def is_tie(s: str) -> bool:
    """Шесть знаков, пятый и шестой — «50»: середина четырёх знаков, округление по шести знакам неоднозначно."""
    return bool(TIE.match(s))


def nudge(s: str, wit: str) -> str:
    """Строка `s` (шесть знаков, середина) сдвинута на 1e-7 в сторону четырёх знаков источника `wit` («0,3726»); источник не из этих двух значений — ValueError."""
    d, w = Decimal(s), Decimal(wit.replace(",", "."))
    low = d.quantize(N4, ROUND_DOWN) if d >= 0 else d.quantize(N4, ROUND_DOWN) - N4
    if w == low + N4:
        return str(d + STEP)
    if w == low:
        return str(d - STEP)
    raise ValueError(f"{s}: источник даёт {wit}, а не {low} или {low + N4}")


def tikery_witness(text: str) -> dict:
    """{(h, бумага): {столбец csv: четыре знака md}} из блоков «## h<N> — …» с таблицей `TIKERY.md`."""
    out, h = {}, None
    for ln in text.splitlines():
        m = re.match(r"## h(\d+) ", ln)
        h = m.group(1) if m else h
        m = re.match(r"([A-Z][A-Z0-9]*)\s+(\d,\d{4})\s+(\d,\d{4})\s+\S+\s*\|\s*(\d,\d{4})\s+(\d,\d{4})\s", ln)
        if m and h:
            out[(h, m.group(1))] = dict(zip(COLS["tikery"], (m.group(i) for i in (2, 3, 4, 5))))
    return out


def stroki_witness(text: str) -> dict:
    """{(блок, строка, h): {столбец csv: четыре знака md}} из блоков «## (а) …» и строк «-- <строка>» `STROKI_SRAVNENIYA.md`."""
    out, blok, name = {}, None, None
    for ln in text.splitlines():
        m = re.match(r"## \((.)\)", ln)
        blok = BLOK.get(m.group(1), blok) if m else blok
        name = ln[3:].strip() if ln.startswith("-- ") else name
        m = re.match(r"(\d+)\s+\S+ · \S+\s+(\d,\d{4})\s+(\d,\d{4})\s+(\d,\d{4})\s+(\d,\d{4})\s+\d/\d", ln)
        if m and blok and name:
            out[(blok, name, m.group(1))] = dict(zip(COLS["stroki"], (m.group(i) for i in (2, 3, 4, 5))))
    return out


KEYS = {"tikery": (("h", "bumaga"), tikery_witness), "stroki": (("blok", "stroka", "h"), stroki_witness)}


def fix(key: str, rows: list, csv_path: Path) -> list:
    """Строки csv `key` с серединами, разрешёнными по md рядом с csv; для других `key` и без md — без изменений. Нет строки md для середины — ValueError."""
    md = Path(csv_path).with_suffix(".md")
    if key not in KEYS or not md.exists():
        return rows
    ids, parse = KEYS[key]
    wit, out = parse(md.read_text(encoding="utf-8")), []
    for r in rows:
        r = dict(r)
        for c in COLS[key]:
            if is_tie(r[c]):
                w = wit.get(tuple(r[i] for i in ids))
                if w is None:
                    raise ValueError(f"{md.name}: нет строки {tuple(r[i] for i in ids)} для значения {r[c]}")
                r[c] = nudge(r[c], w[c])
        out.append(r)
    return out
