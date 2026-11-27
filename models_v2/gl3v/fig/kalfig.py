"""Рисунок «без калибровки / с калибровкой / цель» по семи моделям и трём горизонтам (Ж-313 п. 14, Р3-SV3).

`python3 -W ignore -m models_v2.gl3v.fig.build --write | --check` пишет и сверяет `FIG/fig_kal.csv` и `FIG/fig_kal.png` вместе с рисунками главы 3.
Данные — только из таблиц: M17_ALL.csv (некалиброванный текущий ряд, full 2017–2025), KAL/KAL_OSN.csv (основная спецификация по толкованию (30)),
SVOD/TSELI.csv (цели по М17, толкование (32)). Ряд модели — как в сводке (`svod.data.CURRENT`, `CURRENT_H`). Чисел результатов здесь нет.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

from ..common.data import ROOT
from ..svod import data as sd
from ..svod import ext
from . import plot, render

OUT = ROOT / "docs/otchety/gl3v/FIG"
STEM = "fig_kal"
M17_ALL = ROOT / "docs/otchety/gl3v/M17/M17_ALL.csv"
KAL_OSN = ROOT / "docs/otchety/gl3v/KAL/KAL_OSN.csv"
TSELI = ROOT / "docs/otchety/gl3v/SVOD/TSELI.csv"
COLS = ("model", "h", "series", "kl", "M17_without", "M17_with", "target")


class NoData(Exception):
    """Источник не позволяет построить рисунок (нет файла, ряда, расхождение таблиц)."""


def rows(m17_path: Path = M17_ALL, kal_path: Path = KAL_OSN, tseli_path: Path = TSELI) -> list:
    """21 строка (модель × h): ряд, выбранная КЛ, М17 full без / с калибровкой, цель. У моделей без full (гибрид) значения None."""
    for p in (m17_path, kal_path, tseli_path):
        if not p.exists():
            raise NoData(f"нет файла {p.name}")
    m17 = sd.read_m17(m17_path)
    kal, probs = ext.read_kal(kal_path)
    trows, p2 = sd.read_csv(tseli_path, "TSELI")
    if probs or p2:
        raise NoData("; ".join(probs + p2))
    tgt = {(r["модель"], int(r["h"])): r["цель Ж-312"] for r in trows if r["h"].isdigit()}
    out = []
    for m in sd.MODELS:
        for h in sd.HS:
            key = sd.CURRENT_H.get((m, h), sd.CURRENT[m])
            cur, c = m17.get((key, h, "full")), kal.get((key, h))
            if (m, h) not in tgt:
                raise NoData(f"в TSELI.csv нет строки {m} h={h}")
            t = tgt[(m, h)]
            row = {"model": m, "h": h, "series": key, "kl": None, "M17_without": None, "M17_with": None, "target": None if t == sd.DASH else float(t)}
            if cur is not None:
                if c is None or c.m17 is None or c.kl0 is None:
                    raise NoData(f"в KAL_OSN.csv нет калиброванного full для {key} h={h}")
                if abs(c.kl0 - cur.m17) > ext.TOL_KAL:
                    raise NoData(f"KAL_OSN {key} h={h}: М17 без поправки не равен M17_ALL.csv")
                row.update(kl=c.sel, M17_without=cur.m17, M17_with=c.m17)
            out.append(row)
    return out


def _cell(v) -> str:
    return "" if v is None else (render.FMT.format(v) if isinstance(v, float) else str(v))


def csv_text(rs: list) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLS)
    for r in rs:
        w.writerow([_cell(r[c]) for c in COLS])
    return buf.getvalue()


def write(out: Path = OUT, **src) -> int:
    rs = rows(**src)
    text = csv_text(rs)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (STEM + ".csv.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out / (STEM + ".csv"))
    plot.draw_kal(rs, out / (STEM + ".png"), render.png_tag(text))
    print(f"записано: {STEM}.csv и {STEM}.png в {out}")
    return 0


def problems(out: Path = OUT, **src) -> list:
    from .build import png_description
    text = csv_text(rows(**src))
    p, png = out / (STEM + ".csv"), out / (STEM + ".png")
    bad = []
    if not p.exists():
        bad.append(f"{p.name}: нет файла")
    elif p.read_text(encoding="utf-8") != text:
        bad.append(f"{p.name}: не совпадает с пересборкой из таблиц (нужен --write)")
    tag = png_description(png)
    if tag is None:
        bad.append(f"{png.name}: нет файла или нет sha данных в PNG")
    elif tag != render.png_tag(text):
        bad.append(f"{png.name}: PNG нарисован не по этому CSV (нужен --write)")
    return bad


def check(out: Path = OUT, **src) -> int:
    bad = problems(out, **src)
    for b in bad:
        print("КРАСНОЕ:", b)
    if not bad:
        print(f"ОК: {STEM}.csv равен пересборке из таблиц, {STEM}.png соответствует CSV")
    return 1 if bad else 0
