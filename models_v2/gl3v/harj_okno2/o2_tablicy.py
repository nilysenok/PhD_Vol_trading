"""HARJ-OKNO2: построение таблиц `OKNO2.md` не шире 60 знаков. Окна — строки («окно × горизонты») либо столбцы двух блоков (12, 18, 24, 36 месяцев и 48, 62, расширяющееся) для «окно × год» и «окно × бумага»; `*` — базовая (62 месяца).
Числа берутся из таблиц `o2_metriki`/`o2_dm`, вручную не вписываются."""
from __future__ import annotations

import pandas as pd

from . import o2_spec as S

WIDTH = 60
HS = S.HORIZONS
SHORT = {"O2.W12": "12м", "O2.W18": "18м", "O2.W24": "24м", "O2.W36": "36м", "O2.W48": "48м", "O2.W62": "62м*", "O2.RAS": "расш."}
BLOCKS = (S.IDS[:4], S.IDS[4:])
Y26 = "янв–фев 2026"


def num(x: float, nd: int = 6) -> str:
    return "—" if pd.isna(x) else f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def fmt(x: float, nd: int = 1, sign: bool = True) -> str:
    return "—" if pd.isna(x) else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace(".", ",").replace("-", "−")


def pick(df: pd.DataFrame, col: str, **kw) -> float:
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    return float(df[m][col].iloc[0])


def render(head: list, rows: list) -> list:
    """Строки таблицы по столбцам `head`; шире 60 знаков — отказ."""
    wid = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: "| " + " | ".join(str(c).ljust(wid[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    out = [line(head), "|" + "|".join("-" * (w + 2) for w in wid) + "|"] + [line(r) for r in rows]
    if max(len(x) for x in out) > WIDTH:
        raise ValueError(f"таблица «{head[0]}» шире {WIDTH} знаков: {max(len(x) for x in out)}")
    return out + [""]


def table(head: str, cell) -> list:
    """Строки — окна карточки, столбцы — h1, h5, h22; `cell(окно, h)` — текст ячейки."""
    rows = [[S.label(w) + ("*" if w == S.BASE else "")] + [cell(w, h) for h in HS] for w in S.IDS]
    return render([head] + [f"h{h}" for h in HS], rows)


def blocks(first: str, by_window: dict, labels: list) -> list:
    """Два блока окон (`SHORT` — подписи столбцов); `by_window[окно]` — значения по `labels`."""
    out = []
    for ids in BLOCKS:
        out += render([first] + [SHORT[w] for w in ids], [[lab] + [by_window[w][i] for w in ids] for i, lab in enumerate(labels)])
    return out


def years_tables(G: pd.DataFrame) -> list:
    """«Окно × год»: М17 года (по бумагам) по окнам; последняя строка — январь–февраль 2026."""
    out = []
    for h in HS:
        d = G[G["h"] == h]
        years = sorted(d["god"].unique())
        val = {w: [num(d[(d["okno"] == w) & (d["god"] == y)]["m17_goda"].iloc[0], 4) for y in years] for w in S.IDS}
        out += [f"М17 года, h{h}:", ""] + blocks(f"h{h}", val, [str(y) if y < 2026 else Y26 for y in years])
    return out


def tickers_tables(TK: pd.DataFrame, col: str, period: str) -> list:
    """«Окно × бумага»: QLIKE бумаги по окнам; последняя строка — среднее по 17 бумагам (М17)."""
    out = []
    for h in HS:
        d = TK[TK["h"] == h]
        tk = sorted(d["ticker"].unique())
        val = {w: [num(d[(d["okno"] == w) & (d["ticker"] == t)][col].iloc[0], 4) for t in tk] + [num(d[d["okno"] == w][col].mean(), 4)] for w in S.IDS}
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


def equal_years(RS: pd.DataFrame) -> tuple:
    """(годы, где окно 62 месяца равно расширяющемуся (пары по бумагам и ряды на трёх h), годы различия, строки таблицы «год | пар окно62/расш. по h | равны»)."""
    eq, diff, rows = [], [], []
    for y in S.YEARS_B:
        d = RS[RS["god"] == y].set_index("h")
        same = bool(d["pary_ravny_po_bumagam"].all() and d["ryady_ravny"].all())
        (eq if same else diff).append(y)
        rows.append([str(y) if y < 2026 else Y26] + [f"{d.loc[h, 'n_par_med_okno62']:.0f}/{d.loc[h, 'n_par_med_rasshir']:.0f}" for h in HS] + ["да" if same else "нет"])
    return eq, diff, rows


def years_line(RS: pd.DataFrame) -> list:
    """Отдельная строка «в какие годы окно 62 месяца отличается от расширяющегося» и таблица пар на регрессию."""
    eq, diff, rows = equal_years(RS)
    txt = (f"**В какие годы окно 62 месяца отличается от расширяющегося:** {span(diff) if diff else 'ни в один из годов'}; совпадает (пар по каждой бумаге столько же, ряды прогнозов года равны побитно на h1, h5, h22) в {span(eq) if eq else 'ни одном из годов'}. "
           "«Год» — год даты прогноза; последняя строка — якорь 2026. Число пар на регрессию, медиана по бумагам: окно 62 мес. / расширяющееся.")
    return [txt, ""] + render(["год", "h1", "h5", "h22", "равны"], rows)
