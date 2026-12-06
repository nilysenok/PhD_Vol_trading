"""HARJ-ITOG2: таблицы markdown не шире 60 знаков (блок 7: «таблицы не шире 60 знаков»). Ширина — наибольшая длина строки таблицы в знаках. Слишком широкая таблица делится по столбцам: первые `key` столбцов повторяются в каждой части,
части идут подряд под пометкой «столбцы …»; ни одно число не теряется. Один столбец с ключом, не влезающий в 60 знаков, — ошибка (заголовок надо сократить, а не обрезать)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.harj_itog import it_tekst as IT

WIDTH = 60


def _line(cells: list) -> str:
    return "| " + " | ".join(cells) + " |"


def _width(rows: list) -> int:
    return max(len(_line(r)) for r in rows)


def parts(df: pd.DataFrame, n: int = 4, key: int = 1, width: int = WIDTH) -> list:
    """[(индексы столбцов, строки [заголовок + тело])]: жадное деление; каждая часть — ключевые столбцы и подряд идущие остальные."""
    head = [str(c) for c in df.columns]
    body = [[IT.f(v, n) for v in r] for r in df.itertuples(index=False)]
    allrows = [head] + body
    ks, rest, out, cur = list(range(key)), list(range(key, len(head))), [], []
    for i in rest:
        trial = ks + cur + [i]
        if cur and _width([[r[j] for j in trial] for r in allrows]) > width:
            out.append(ks + cur)
            cur = []
        cur.append(i)
        if _width([[r[j] for j in ks + cur] for r in allrows]) > width:
            raise ValueError(f"столбец «{head[i]}» с ключом не помещается в {width} знаков: сократите заголовок")
    if cur or not rest:
        out.append(ks + cur)
    return [(idx, [[r[j] for j in idx] for r in allrows]) for idx in out]


def md(df: pd.DataFrame, n: int = 4, key: int = 1, width: int = WIDTH) -> str:
    """Таблица (или несколько частей, если одна шире `width`); пустой DataFrame — только заголовок."""
    texts = []
    for k, (idx, rows) in enumerate(parts(df, n, key, width)):
        t = _line(rows[0]) + "\n|" + "---|" * len(rows[0]) + "\n" + "\n".join(_line(r) for r in rows[1:])
        if k:
            t = f"Продолжение (столбцы: {', '.join(rows[0][key:])}):\n\n{t}"
        texts.append(t.rstrip("\n"))
    return "\n\n".join(texts)


def table_widths(text: str) -> list:
    """[(номер строки, ширина)] строк таблиц текста (строки на `|`, в том числе внутри ```): проверка ширины для тестов и гейта."""
    return [(i + 1, len(s.rstrip())) for i, s in enumerate(text.splitlines()) if s.lstrip().startswith("|")]


def too_wide(text: str, width: int = WIDTH) -> list:
    return [(i, w) for i, w in table_widths(text) if w > width]
