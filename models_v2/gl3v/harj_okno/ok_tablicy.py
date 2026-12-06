"""HARJ-OKNO: таблицы `OKNO.md` «окно × год», «окно × бумага» (QLIKE, три горизонта; блок 7: «по бумагам и по годам») и строка о совпадении окна базовой с расширяющимся — по таблицам `OKNO_GODA.csv`, `OKNO_TIKERY.csv`, `OKNO_PARY_ZAMENY.csv`.
Числа не вписываются руками; таблицы не шире 60 знаков (окна делятся на два блока: 1; 1,5; 2; 3 года и 4; 5,5; расширяющееся); `*` — базовая. Периоды: «до 2025» (в csv метка `A`) и «до 03.02.2026» (`B`)."""
from __future__ import annotations

import pandas as pd

from . import ok_spec as S

WIDTH = 60
SHORT = {"OK.W1": "1", "OK.W15": "1,5", "OK.W2": "2", "OK.W3": "3", "OK.W4": "4", "OK.W55": "5,5*", "OK.RAS": "расш."}
BLOCKS = (S.IDS[:4], S.IDS[4:])
Y26 = "янв–фев 2026"


def num(x: float, nd: int = 4) -> str:
    return "—" if pd.isna(x) else f"{x:.{nd}f}".replace(".", ",")


def grid(first: str, ids: tuple, rows: list) -> list:
    """Строки таблицы: первый столбец `first`, затем окна `ids` (подписи — `SHORT`); `rows` — [[метка, значение по каждому окну]]; шире 60 знаков — отказ."""
    head = [first] + [SHORT[w] for w in ids]
    wid = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: "| " + " | ".join(str(c).ljust(wid[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    out = [line(head), "|" + "|".join("-" * (w + 2) for w in wid) + "|"] + [line(r) for r in rows]
    if max(len(x) for x in out) > WIDTH:
        raise ValueError(f"таблица «{first}» шире {WIDTH} знаков")
    return out + [""]


def blocks(first: str, rows_by_window: dict, labels: list) -> list:
    """Два блока окон одной таблицы: `rows_by_window[окно]` — значения по `labels`."""
    out = []
    for ids in BLOCKS:
        out += grid(first, ids, [[lab] + [rows_by_window[w][i] for w in ids] for i, lab in enumerate(labels)])
    return out


def years_tables(G: pd.DataFrame) -> list:
    """«Окно × год»: М17 года (по бумагам) по окнам, годы 2017–2025 и январь–февраль 2026 (отдельной строкой); по горизонту."""
    out = []
    for h in S.HORIZONS:
        d = G[G["h"] == h]
        years = sorted(d["god"].unique())
        val = {w: [num(d[(d["okno"] == w) & (d["god"] == y)]["m17_goda"].iloc[0]) for y in years] for w in S.IDS}
        out += [f"М17 года, h{h} (окна — в годах; `*` — базовая; последняя строка — январь–февраль 2026):", ""] + blocks(f"h{h}", val, [str(y) if y < 2026 else Y26 for y in years])
    return out


def tickers_tables(TK: pd.DataFrame, col: str, period: str) -> list:
    """«Окно × бумага»: QLIKE бумаги по окнам (период `period`, столбец `col`), последняя строка — среднее по 17 бумагам (М17); по горизонту."""
    out = []
    for h in S.HORIZONS:
        d = TK[TK["h"] == h]
        tk = sorted(d["ticker"].unique())
        val = {w: [num(d[(d["okno"] == w) & (d["ticker"] == t)][col].iloc[0]) for t in tk] + [num(d[d["okno"] == w][col].mean())] for w in S.IDS}
        out += [f"QLIKE по бумагам, период {period}, h{h}:", ""] + blocks(f"h{h}", val, tk + ["М17"])
    return out


def span(years: list) -> str:
    """[2017, 2018, 2019] → «2017–2019»; разрывы — через запятую."""
    out, i = [], 0
    while i < len(years):
        j = i
        while j + 1 < len(years) and years[j + 1] == years[j] + 1:
            j += 1
        out.append(f"{years[i]}" if i == j else f"{years[i]}–{years[j]}")
        i = j + 1
    return ", ".join(out)


def equal_years(G: pd.DataFrame, PZ: pd.DataFrame) -> tuple:
    """(годы 2017–2025, в которые окно базовой равно расширяющемуся: пар на регрессию по каждой бумаге и М17 года на трёх горизонтах; строки таблицы «год | пар у базовой по горизонтам | равно»)."""
    base, ras = S.BASE, "OK.RAS"
    f = PZ[PZ["scope"] == "full"]
    eq, rows = [], []
    for y in S.YEARS:
        same, med = True, []
        for h in S.HORIZONS:
            a = f[(f["okno"] == base) & (f["h"] == h) & (f["god"] == y)].set_index("ticker")["n_par"]
            b = f[(f["okno"] == ras) & (f["h"] == h) & (f["god"] == y)].set_index("ticker")["n_par"]
            g = G[(G["h"] == h) & (G["god"] == y)].set_index("okno")["m17_goda"]
            same &= bool((a == b).all()) and abs(float(g[base] - g[ras])) <= 1e-12
            med.append(f"{a.median():.0f}")
        rows.append([str(y)] + med + ["да" if same else "нет"])
        if same:
            eq.append(y)
    return eq, rows


def same_as_expanding(G: pd.DataFrame, PZ: pd.DataFrame) -> list:
    """Строки о совпадении окна базовой с расширяющимся и таблица числа пар на регрессию по якорям (медиана по бумагам; `OKNO_PARY_ZAMENY.csv`)."""
    eq, rows = equal_years(G, PZ)
    head = ["год", "h1", "h5", "h22", "= расш."]
    wid = [max(len(r[i]) for r in [head] + rows) for i in range(5)]
    line = lambda r: "| " + " | ".join(c.ljust(wid[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    tab = [line(head), "|" + "|".join("-" * (w + 2) for w in wid) + "|"] + [line(r) for r in rows] + [""]
    if eq:
        txt = (f"В {span(eq)} годах окно базовой (5,5 года) совпадает с расширяющимся: пар на регрессию столько же по каждой бумаге, М17 года равны на трёх горизонтах (до 1e-12) — данные начинаются в июне 2014 года, "
               "и окно включает все доступные наблюдения; в остальные годы окно скользящее. Число пар на регрессию у базовой (медиана по бумагам, `OKNO_PARY_ZAMENY.csv`):")
    else:
        txt = "Окно базовой не совпадает с расширяющимся ни в один из лет 2017–2025. Число пар на регрессию у базовой (медиана по бумагам, `OKNO_PARY_ZAMENY.csv`):"
    return [txt, ""] + tab
