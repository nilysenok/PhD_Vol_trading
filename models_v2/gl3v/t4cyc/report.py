"""Выходы листа CYC: `--write` пишет CYC.md и четыре CSV; `--check` пересобирает и сверяет, не пишет; `--lgb-block-check` — гейт G7."""
from __future__ import annotations

import sys

from . import build, doc, inputs
from .build import COLS_ABL, COLS_LGB, COLS_REASONS, COLS_TABLE, FILES, OUT, to_csv
from .lgb import MARK
from .src import CycError, P, Src


def render_all(src: Src, d: dict | None = None) -> dict:
    d = d or build.gather(src)
    return {FILES["table"]: to_csv(COLS_TABLE, build.table_rows(d)), FILES["reasons"]: to_csv(COLS_REASONS, build.reason_rows(d)),
            FILES["abl"]: to_csv(COLS_ABL, d["abl"]), FILES["lgb"]: to_csv(COLS_LGB, d["c14"] + d["c15"]), FILES["doc"]: doc.render(d)}


def archive_inputs(src: Src) -> None:
    """Архивная копия перезаписываемых входов (класс № 178). Существующая копия не меняется; нет копии — берётся живой файл, если его sha из задания."""
    for rel in inputs.ARCHIVED:
        a = src.root / inputs.archive_path(rel)
        if a.is_file():
            continue
        if src.sha16(P + rel) != inputs.SHA[rel]:
            raise CycError(f"{rel} изменён после записи CYC и архивной копии нет: восстановить из коммита выпуска")
        a.parent.mkdir(parents=True, exist_ok=True)
        a.write_bytes(src.text(P + rel).encode("utf-8"))


def write(src: Src) -> int:
    files = render_all(src)
    out = src.root / OUT
    out.mkdir(parents=True, exist_ok=True)
    archive_inputs(src)
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    print(f"записано файлов: {len(files)} в {OUT}")
    return 0


def snapshot(src: Src) -> dict:
    d = src.root / OUT
    return {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(d.glob("*"))} if d.is_dir() else {}


def check_diffs(src: Src, d: dict | None = None) -> list:
    bad = []
    for name, text in render_all(src, d).items():
        if not src.exists(OUT + name):
            bad.append(f"нет файла {OUT}{name}")
        elif src.text(OUT + name) != text:
            bad.append(f"{name} не совпадает с пересборкой")
    return bad


def check(src: Src) -> int:
    before = snapshot(src)
    bad = check_diffs(src)
    written = sum(1 for k, v in snapshot(src).items() if before.get(k) != v) + sum(1 for k in before if k not in snapshot(src))
    if bad or written:
        print("ОТКАЗ:", "; ".join(bad) or f"файлов записано {written}")
        return 1
    print("CYC.md совпадает с пересборкой; файлов записано 0; N цикла по своим id")
    return 0


def lgb_block_diffs(src: Src, d: dict | None = None) -> list:
    d = d or build.gather(src)
    bad = []
    md = src.text(OUT + FILES["doc"]) if src.exists(OUT + FILES["doc"]) else ""
    if f"## 6. {MARK}" not in md:
        bad.append("в CYC.md нет раздела с пометкой «циклы LightGBM, не гибрид»")
    lg = src.csv(OUT + FILES["lgb"]) if src.exists(OUT + FILES["lgb"]) else []
    if {r["cycle"] for r in lg} != {"C14", "C15"}:
        bad.append("в CYC_LGB.csv нет ровно циклов C14 и C15")
    if any(r["block"] != MARK or r["in_hybrid_total"] != "нет" for r in lg):
        bad.append("в CYC_LGB.csv у строки нет пометки или она входит в итог гибрида")
    for name in (FILES["table"], FILES["reasons"]):
        if src.exists(OUT + name) and any(r["cycle"] in ("C14", "C15") for r in src.csv(OUT + name)):
            bad.append(f"в {name} есть строки C14/C15: они попали в таблицу гибрида")
    if any(r["cycle"] in ("C14", "C15") for r in d["rows"] + d["steps"]):
        bad.append("C14/C15 есть в строках гибрида (счёт «принято N из M»)")
    return bad


def lgb_block_check(src: Src) -> int:
    bad = lgb_block_diffs(src)
    if bad:
        print("ОТКАЗ:", "; ".join(bad))
        return 1
    print("C14, C15: вне итога гибрида; пометка есть")
    return 0


def main(argv: list) -> int:
    cmds = {"--write": write, "--check": check, "--lgb-block-check": lgb_block_check}
    if len(argv) != 1 or argv[0] not in cmds:  # неизвестный флаг не пишет ничего (класс № 212 в)
        print("использование: python3 -m models_v2.gl3v.t4cyc.report " + " | ".join(cmds))
        return 2
    try:
        return cmds[argv[0]](Src())
    except CycError as e:
        print(f"ОТКАЗ: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
