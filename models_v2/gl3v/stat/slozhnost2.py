"""Р5-SLOZH: таблица сложности V2 (толкования (43), (88), (91), (92)) и граница Парето «точность — сложность». Блок Ж-316 п. 5, 7.

python3 -W ignore -m models_v2.gl3v.stat.slozhnost2 --write | --check
`--write` собирает снимок входов `STAT/SLOZH2_INPUTS.json` (sha источников внутри) и пишет `SLOZHNOST_V2.csv`, `SLOZHNOST.md`, `PARETO_h{1,5,22}.png`.
`--check` строит таблицу по снимку, сверяет CSV и текст побайтно, проверяет наличие рисунков; ничего не пишет, время не измеряет (класс № 178).
Время HAR-J h22 измеряет `slozhnost2_time --measure` (отдельно, пишет `SLOZH2_TIME.json`).
"""
from __future__ import annotations

import json
import sys

from . import series as S
from .csvio import to_text
from .slozhnost2_md import md_text
from .slozhnost2_par import mark, plot
from .slozhnost2_rows import build_rows
from .slozhnost2_src import collect
from .slozhnost2_why import add_why

OUT = S.STAT / "SLOZHNOST_V2.csv"
MD = S.STAT / "SLOZHNOST.md"
SNAP = S.STAT / "SLOZH2_INPUTS.json"
PNG = [S.STAT / f"PARETO_h{h}.png" for h in (1, 5, 22)]
COLS = ["h", "model", "version", "kinds", "status", "kl", "m17_dev", "features", "params", "params_note", "components", "components_note", "fit_s", "pred_ms",
        "time_note", "pareto_model", "pareto_all", "why"]


def build(snap: dict) -> tuple:
    rows = build_rows(snap)
    mark(rows)
    add_why(snap, rows)
    return rows, to_text(rows, COLS), md_text(rows, snap)


def write() -> int:
    snap = collect()
    rows, csv_text, md = build(snap)
    SNAP.write_text(json.dumps(snap, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    OUT.write_text(csv_text, encoding="utf-8")
    MD.write_text(md, encoding="utf-8")
    for h, p in zip((1, 5, 22), PNG):
        plot(rows, h, p)
    print(f"записано {OUT.name}, {MD.name}, {len(PNG)} рисунка, {SNAP.name}: строк {len(rows)}")
    return 0


def check() -> int:
    if not SNAP.exists():
        print(f"ОТКАЗ: нет снимка входов {SNAP.name}: нужен `--write`")
        return 1
    _, csv_text, md = build(json.loads(SNAP.read_text(encoding="utf-8")))
    bad = [p.name for p, t in ((OUT, csv_text), (MD, md)) if not p.exists() or p.read_text(encoding="utf-8") != t] + [p.name for p in PNG if not p.exists()]
    print("OK: таблица, текст и рисунки совпадают с пересчётом по снимку" if not bad else "ОТКАЗ: расходятся или нет файлов: " + ", ".join(bad))
    return 1 if bad else 0


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("usage: slozhnost2 --write | --check", file=sys.stderr)
        return 2
    return write() if argv == ["--write"] else check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
