"""Данные рисунков: строки CSV `FIG_ITOG_<н>.csv` — первоначальная / воспроизведённая / итоговая версии из одних рядов с таблицами."""
from __future__ import annotations

import csv
import io
import math

from . import spec
from .src import cell

COLS = ("рисунок", "ряд", "x", "период", "первоначальная", "воспроизведённая", "итоговая", "статус", "версия", "полная_М17_табл_3.6",
        "источник_итоговой", "агрегация")
WAIT = "ждёт: ряда этой модели в снимке TAB3 нет"


class Ctx:
    """Входы построения: ячейки TAB_ITOG (tabs), первоначальные числа (orig), ряды снимка (res), печатные ряды (pr)."""

    def __init__(self, tabs: dict, orig: dict, res: dict, pr: dict):
        self.tabs, self.orig, self.res, self.pr = tabs, orig, res, pr


def _row(fig, series, x, period=None, **kw) -> dict:
    r = dict.fromkeys(COLS, None)
    r.update(рисунок=fig.num, ряд=series, x=x, период=period or fig.period, агрегация=fig.agg, статус="ок",
             источник_итоговой=f"TAB_ITOG_{fig.table}.csv, столбец «итоговый»")
    r.update(kw)
    return r


def _mean(vals: list):
    return None if any(v is None for v in vals) else sum(vals) / len(vals)


def _pair(fig, c: Ctx) -> list:
    rows = []
    for h in (fig.h,) if fig.h else spec.HS:
        for m in fig.models:
            f = {k: cell(c.tabs["3.1"], f"H={h}", m, k) for k in ("воспроизведённый", "итоговый")}
            rows.append(_row(fig, m, h, первоначальная=c.orig[fig.num][f"H={h}"][m], воспроизведённая=f["воспроизведённый"],
                             итоговая=f["итоговый"], версия="T2019 (тест 2019), см. TAB_ITOG_3.1"))
    return rows


def _t5(c: Ctx, m: str, h: int) -> dict:
    return {k: cell(c.tabs["3.5"], m, f"H = {h}", k) for k in ("воспроизведённый", "итоговый")}


def _seven(fig, c: Ctx) -> list:
    rows = []
    for m in fig.models:
        for h in spec.HS:
            f = _t5(c, m, h)
            st = "ок" if f["итоговый"] is not None else "ждёт: ряда теста 2019 для этой модели до цикла 4 нет"
            rows.append(_row(fig, m, h, первоначальная=c.orig["3.6"][m][h], воспроизведённая=f["воспроизведённый"],
                             итоговая=f["итоговый"], статус=st, версия="T2019 (тест 2019), см. TAB_ITOG_3.5"))
    return rows


def _cat(fig, c: Ctx) -> list:
    rows = []
    for name, members in spec.CATS:
        for h in spec.HS:
            f = [_t5(c, m, h) for m in members]
            fin = _mean([x["итоговый"] for x in f])
            rows.append(_row(fig, name, h, первоначальная=c.orig["3.5"][name][h], воспроизведённая=_mean([x["воспроизведённый"] for x in f]),
                             итоговая=fin, статус="ок" if fin is not None else "ждёт: нет итогового значения у " + "/".join(members),
                             версия="среднее: " + ", ".join(members)))
    return rows


def _year_val(c: Ctx, m: str, h: int, y: int) -> tuple:
    """(значение, статус): общие ключи семи рядов; 2017 — свои ключи модели (год на общих ключах не определён)."""
    r = c.res[h]
    by_year, own_by_year = ((r["hjx"]["by_year"], r["hjx"]["own_by_year"]) if m == "HAR-J" else (r["by_year"].get(m), r["own_by_year"].get(m)))  # R14: рядом с гибридом — точная HAR-J
    v = by_year.get(y) if by_year is not None else None
    if v is not None and math.isfinite(v):
        return float(v), "ок"
    own = own_by_year.get(y) if own_by_year is not None else None
    if own is not None and math.isfinite(own):
        return float(own), "свои ключи модели (на общих ключах год не определён)"
    return None, WAIT


def _repro_year(c: Ctx, m: str, h: int, y: int):
    if m == "HAR-J":
        return cell(c.tabs["3.2"], str(y), f"QLIKE H = {h}", "воспроизведённый")
    return c.pr.get((m, h), {}).get(y)


def _year(fig, c: Ctx) -> list:
    r, rows = c.res[fig.h], []
    for m in fig.models:
        meta = r["hjx"]["meta"] if m == "HAR-J" else r["meta"][m]  # R14 (Ж-332): HAR-J рядом с гибридом — сильнейшая (точная) версия
        ver = meta["label"] if "label" in meta else f"нет: {meta.get('wait', '')}"
        full = r["hjx"]["row"]["qlike_m17"] if m == "HAR-J" else (r["rows"][m]["qlike_m17"] if m in r["rows"] else None)
        for y in spec.YEARS:
            v, st = _year_val(c, m, fig.h, y)
            srcname = ("TAB_ITOG_3.2_HJX.csv, столбец «итоговый» (2017 — «исправленный»): точная HAR-J" if m == "HAR-J"
                       else "ряд версии из снимка TAB3 (те же ряды и ключи, что в TAB_ITOG_3.6)")
            rows.append(_row(fig, m, y, первоначальная=c.orig[fig.num][m][y], воспроизведённая=_repro_year(c, m, fig.h, y),
                             итоговая=v, статус=st, версия=ver, источник_итоговой=srcname, **{"полная_М17_табл_3.6": full}))
    return rows


_KIND = {"pair_h": _pair, "pair_all": _pair, "cat": _cat, "seven": _seven, "year": _year}


def build(fig, c: Ctx) -> list:
    return _KIND[fig.kind](fig, c)


def fmt(v) -> str:
    return "" if v is None else (f"{v:.6f}" if isinstance(v, float) else str(v))


def to_csv(rows: list) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLS)
    for r in rows:
        w.writerow([fmt(r[k]) for k in COLS])
    return buf.getvalue()
