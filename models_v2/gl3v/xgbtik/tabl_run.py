"""Проект таблицы гиперпараметров и описание модели для версии «XGBoost по каждому тикеру».

  python3 -m models_v2.gl3v.xgbtik.tabl_run --write            # версии по горизонтам (круг 7, `tabl_k7`): h1 — картина А из svodka/VYBOR.csv, h5 и h22 — krug_7/VYBOR.csv;
                                                               # файлы в docs/plany/xgb/tik/tabl/ и описание модели docs/plany/xgb/tik/gl3/OPISANIE_2_2_3.md
  python3 -m models_v2.gl3v.xgbtik.tabl_run --check            # пересобирает в памяти и сверяет с файлами; ничего не пишет; код 1 при расхождении
  python3 -m models_v2.gl3v.xgbtik.tabl_run --write --stupen T12_15 --forma T2p   # одна версия на все горизонты: файлы с суффиксом __<ступень>_<форма>

Читает только мету ячеек (json), сетки, VYBOR.csv и TABL_2_8_PROEKT.csv; прогнозы и метрики full / 2019 не читаются. Текст диссертации не правится.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import store, tabl_cells, tabl_csv, tabl_forma, tabl_gp, tabl_koef, tabl_md, tabl_model, tabl_otbor, tabl_sravn, tabl_vybor
from .consts import ANCHORS, CELLS, HORIZONS, ROOT
from .tabl_cfg import COEF_YEARS, GENERAL, GRIDS, OUT, VYBOR, path_of, suffix
from .tabl_md import RUN


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def head(c: dict) -> str:
    src = "картина А в `svodka/VYBOR.csv`" if not c["explicit"] else "задана явно (`--stupen`, `--forma`)"
    rows = [(rel(p), s) for p, s in c["inputs"]] + [(f"ячейки `{c['stupen']}` (сводка ключей)", c["digest"])]
    t = "| вход | sha256 |\n|---|---|\n" + "\n".join(f"| `{a}` | {b} |" for a, b in rows)
    return (f"# Проект таблицы гиперпараметров и описание модели: XGBoost по каждому тикеру\n\nВерсия: ступень `{c['stupen']}`, форма прогноза `{c['forma']}`; "
            f"источник выбора — {src}. Проект: текст диссертации и таблицы не правились. Собрано `{RUN} --write` (сверка — `--check`); "
            f"читается только мета ячеек, прогнозы и метрики не читаются.\n\n{tabl_md.verdict(c)}\n\n{t}")


def collect(stupen: str, forma: str, explicit: bool, *, root=CELLS, vybor=VYBOR, general=GENERAL, grids=GRIDS, forms=None, tickers=None,
            anchors=ANCHORS, horizons=HORIZONS, coef_years=COEF_YEARS) -> dict:
    cells = tabl_cells.load(stupen, root, tickers, anchors, horizons)
    gp = tabl_gp.analyze(cells, horizons, grids)
    fx = tabl_model.facts(stupen, cells, horizons, anchors)
    if fx["regs"]:
        tabl_koef.check_len(stupen, fx["regs"], cells)
    ins = [(general, store.sha_file(general))]
    if gp["grid"] is not None:
        ins.insert(0, (gp["grid"]["file"], store.sha_file(gp["grid"]["file"])))
    if not explicit:
        ins.insert(0, (vybor, store.sha_file(vybor)))
    return {"stupen": stupen, "forma": forma, "explicit": explicit, "horizons": tuple(horizons), "gp": gp, "fx": fx, "cells": cells, "form": tabl_forma.describe(forma, forms),
            "how": tabl_model.how(gp, cells), "unit": "якорь" if gp["common"] else "ячейка (бумага × якорь)", "unit_gen": "якорей" if gp["common"] else "ячеек",
            "n_tick": len(next(iter(cells.values()))), "n_anchor": len(anchors), "coef_years": [y for y in coef_years if y in anchors],
            "koef_rows": tabl_koef.rows(fx["regs"], cells, horizons, anchors) if fx["regs"] else [], "inputs": ins, "digest": tabl_cells.keys_digest(cells),
            "sravn_rows": tabl_sravn.rows(general, gp, fx, horizons)}


def build(stupen: str, forma: str, explicit: bool, out: Path = OUT, **kw) -> dict:
    """{путь файла: текст} всех выходов проекта (ничего не пишет)."""
    c = collect(stupen, forma, explicit, **kw)
    sfx = suffix(stupen, forma, explicit)
    c["koef_name"] = path_of("koef", "csv", sfx, out).name
    otbor = c["fx"]["otbor"]
    sel_md = [f"## {tabl_otbor.SECTION}\n\n" + tabl_otbor.md(otbor, path_of("otbor", "csv", sfx, out).name)] if otbor else []
    md = "\n\n".join([
        head(c), "## Таблица гиперпараметров\n\n" + tabl_md.table(c), tabl_md.notes(c), "## Состав модели\n\n" + tabl_md.sostav(c)] + sel_md + [
        "## Коэффициенты опоры по бумагам\n\n" + tabl_md.koef(c), "## Сравнение с общей моделью по сложности\n\nЗначения общей модели — из `"
        + rel(kw.get("general", GENERAL)) + "` как есть, не пересчитаны.\n\n" + tabl_md.sravn(c),
        f"Пересборка: `{RUN} --write`; другая версия: `{RUN} --write --stupen <ступень> --forma <форма>`."]) + "\n"
    files = {path_of("md", "md", sfx, out): md,
             path_of("csv", "csv", sfx, out): tabl_csv.main_csv(c["gp"], c["fx"], c["how"], c["horizons"]),
             path_of("koef", "csv", sfx, out): tabl_csv.koef_csv(c["koef_rows"]),
             path_of("sravn", "csv", sfx, out): tabl_csv.sravn_csv(c["sravn_rows"])}
    if otbor:
        files[path_of("otbor", "csv", sfx, out)] = tabl_csv.dump(tabl_otbor.HEAD_CSV, tabl_otbor.csv_rows(otbor))
    return files


def write(files: dict) -> None:
    for p, text in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def diff(files: dict) -> list:
    """Имена файлов, чьё содержимое на диске не совпадает с пересобранным (нет файла — тоже расхождение). Ничего не пишет."""
    return [p.name for p, text in files.items() if not p.exists() or p.read_text(encoding="utf-8") != text]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--stupen")
    ap.add_argument("--forma")
    a = ap.parse_args(argv)
    if a.stupen is None and a.forma is None:  # без явной версии: версии по горизонтам из двух файлов VYBOR (h1 — картина А, h5 и h22 — выбранные пары круга 7)
        from . import tabl_k7
        versions = tabl_k7.versions_from_files()
        files, label = tabl_k7.build(versions), "версии " + ", ".join(f"h{h}: {s} · {f}" for h, (s, f) in versions.items())
    else:
        stupen, forma, explicit = tabl_vybor.resolve(a.stupen, a.forma)
        files, label = build(stupen, forma, explicit), f"версия {stupen} · {forma}"
    if a.write:
        write(files)
        print(f"записано {len(files)} файлов: {label}")
        return 0
    bad = diff(files)
    print(("расхождение: " + ", ".join(bad)) if bad else f"совпадает ({len(files)} файлов): {label}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
