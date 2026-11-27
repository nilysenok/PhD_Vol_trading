"""Генератор рисунков главы 3 из рядов (Р2-FIG): `python3 -W ignore -m models_v2.gl3v.fig.build --write | --check`.

`--write` читает сводки М17 (`docs/otchety/gl3v/M17/`) и TAB_FIG_SERIES.csv, пишет в `docs/otchety/gl3v/FIG/` CSV данных каждого
рисунка, FIG_REESTR.md и PNG. `--check` пересобирает CSV и FIG_REESTR.md из таблиц и сверяет побайтно, ничего не пишет; PNG не
сверяется по пикселям (зависит от версии matplotlib), проверяется наличие и совпадение записанного в PNG sha256 с sha256 его CSV.
Любой другой аргумент и запуск без аргумента — отказ (rc 2), ничего не пишется.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

from ..common.data import ROOT
from . import data, plot, render, tables
from .tables import NoSeries

OUT = ROOT / "docs/otchety/gl3v/FIG"
SIG = b"\x89PNG\r\n\x1a\n"


def png_description(p: Path) -> str | None:
    """Текст поля Description из tEXt-блоков PNG (без PIL); None — файла нет или поля нет."""
    if not p.exists():
        return None
    b = p.read_bytes()
    if not b.startswith(SIG):
        return None
    i = len(SIG)
    while i + 8 <= len(b):
        n, typ = struct.unpack(">I4s", b[i:i + 8])
        body = b[i + 8:i + 8 + n]
        if typ == b"tEXt" and body.split(b"\0", 1)[0] == b"Description":
            return body.split(b"\0", 1)[1].decode("latin-1")
        i += 12 + n
    return None


def assemble(m17_dir: Path = tables.M17_DIR, tab_dir: Path = tables.TAB_DIR) -> tuple:
    """(FigData по рисункам, {файл: текст}) из таблиц; при отсутствии ряда — NoSeries."""
    t = tables.load(m17_dir, tab_dir)
    d = data.build_all(t)
    return d, render.files(d, t)


def _put(p: Path, text: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


def write(out: Path = OUT, m17_dir: Path = tables.M17_DIR, tab_dir: Path = tables.TAB_DIR) -> int:
    d, files = assemble(m17_dir, tab_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        _put(out / name, text)
    for x in d:
        plot.draw(x, out / f"{x.fig.stem}.png", render.png_tag(files[f"{x.fig.stem}.csv"]))
    print(f"записано: {len(d)} рисунков, {len(d)} CSV, FIG_REESTR.md в {out}")
    return 0


def problems(out: Path, files: dict, d: list) -> list:
    bad = []
    for name, text in files.items():
        p = out / name
        if not p.exists():
            bad.append(f"{name}: нет файла")
        elif p.read_text(encoding="utf-8") != text:
            bad.append(f"{name}: не совпадает с пересборкой из таблиц (нужен --write)")
    for x in d:
        png = out / f"{x.fig.stem}.png"
        tag = png_description(png)
        if tag is None:
            bad.append(f"{png.name}: нет файла или нет sha данных в PNG")
        elif tag != render.png_tag(files[f"{x.fig.stem}.csv"]):
            bad.append(f"{png.name}: PNG нарисован не по этому CSV (нужен --write)")
    return bad


def check(out: Path = OUT, m17_dir: Path = tables.M17_DIR, tab_dir: Path = tables.TAB_DIR) -> int:
    d, files = assemble(m17_dir, tab_dir)
    bad = problems(out, files, d)
    for b in bad:
        print("КРАСНОЕ:", b)
    if not bad:
        print(f"ОК: {len(d)} рисунков; CSV и FIG_REESTR.md равны пересборке из таблиц, PNG соответствуют CSV")
    return 1 if bad else 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("использование: python3 -m models_v2.gl3v.fig.build --write | --check", file=sys.stderr)
        return 2
    from . import kalfig  # рисунок «без калибровки / с калибровкой / цель» (Р3-SV3)
    try:
        if argv[0] == "--write":
            return write() or kalfig.write()
        return max(check(), kalfig.check())
    except (NoSeries, kalfig.NoData) as e:
        print("ОТКАЗ:", e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
