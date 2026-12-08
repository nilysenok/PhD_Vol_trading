"""Лист ИТ-Л5 (блок X-026): манифест sha256 всех файлов, от которых зависит выбранная версия круга 11.

  python3 -m models_v2.gl3v.xgbtik.st41_manifest --write   (собрать список, посчитать sha256 и размер, записать MANIFEST_X026.csv)
  python3 -m models_v2.gl3v.xgbtik.st41_manifest --check   (пересчитать и сверить; расхождение — перечень и код 1; ничего не пишет)

Зачем: ячейки, ряды опоры и матрица лежат в `data/regen` (в git не входят), а файл манифеста отслеживается. Манифест фиксирует состояние файлов на момент записи
(не на момент открытия круга 11: хэшей ячеек тогда никто не записал). Версия берётся из `krug_11/VYBOR_K11.csv` — в код не вписана.

Состав (пути — от `data/regen/gl3v/XGBTIK/`): ячейки и остатки ступеней версии, их опоры без деревьев (`T28<опора>_0`) и всех источников по полю `source` в мете ячеек (цепочка общих деревьев);
ряды опоры `opora_k14/opora_<опора>_h{1,5,22}.{parquet,sha256}`; `gains/` (входы деревьев: отбор признаков); `matrica_234.parquet`; `ryady_x026/` и `ryady_x032/` (ряды для гибрида); `period2/` целиком.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

from .consts import DIR, DOC, HORIZONS

OUT = DOC / "itog_x026" / "MANIFEST_X026.csv"
VYBOR = DOC / "krug_11" / "VYBOR_K11.csv"
HEAD = ("path", "size", "sha256")
SHOW = 40


class ManifestError(Exception):
    """Нет файла или каталога, без которого состав версии не собрать."""


def version_stages(vybor: Path = VYBOR) -> list:
    with open(vybor, newline="", encoding="utf-8") as f:
        names = [r["stupen"] for r in csv.DictReader(f, delimiter=";")]
    if not names:
        raise ManifestError(f"{vybor}: нет строк версии")
    return list(dict.fromkeys(names))


def stage_closure(stages: list, cells: Path) -> tuple:
    """(ступени: версия + опоры без деревьев + источники по цепочке `source`, имена опор) — по мете ячеек."""
    todo, seen, opory = list(stages), [], []
    while todo:
        st = todo.pop(0)
        if st in seen:
            continue
        metas = sorted((cells / st).glob("*.json"))
        if not metas:
            raise ManifestError(f"нет ячеек ступени {st} в {cells}")
        seen.append(st)
        for js in metas:
            m = json.loads(js.read_text(encoding="utf-8"))
            if m.get("opora") and m["opora"] not in opory:
                opory.append(m["opora"])
            if m.get("source"):
                todo.append(m["source"])
    for o in opory:
        if f"T28{o}_0" not in seen:
            seen.append(f"T28{o}_0")
            if not list((cells / f"T28{o}_0").glob("*.json")):
                raise ManifestError(f"нет ячеек опоры без деревьев T28{o}_0")
    return seen, opory


def _tree(base: Path, sub: str) -> list:
    d = base / sub
    files = [p for p in d.rglob("*") if p.is_file()] if d.is_dir() else []
    if not files:
        raise ManifestError(f"нет файлов в {sub}/")
    return files


def collect(base: Path = DIR, vybor: Path = VYBOR) -> list:
    """Относительные пути (posix, по возрастанию) всех файлов, от которых зависит версия."""
    stages, opory = stage_closure(version_stages(vybor), base / "cells")
    found = [base / "matrica_234.parquet"]
    for st in stages:
        found += _tree(base, f"cells/{st}") + _tree(base, f"ostatki/{st}")
    for o in opory:
        found += [base / "opora_k14" / f"opora_{o}_h{h}.{ext}" for h in HORIZONS for ext in ("parquet", "sha256")]
    for sub in ("gains", "ryady_x026", "period2") + (("ryady_x032",) if (base / "ryady_x032").is_dir() else ()):  # ряды блока X-032: есть каталог — входят (пропажа файла видна в сверке с манифестом)
        found += _tree(base, sub)
    miss = [str(p.relative_to(base)) for p in found if not p.is_file()]
    if miss:
        raise ManifestError("нет файлов: " + ", ".join(miss[:10]))
    return sorted({p.relative_to(base).as_posix() for p in found})


def sha_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(base: Path = DIR, vybor: Path = VYBOR) -> list:
    return [(rel, (base / rel).stat().st_size, sha_of(base / rel)) for rel in collect(base, vybor)]


def write_csv(rows: list, out: Path = OUT) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";", lineterminator="\n")
        w.writerow(HEAD)
        w.writerows(rows)


def read_csv(path: Path = OUT) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f, delimiter=";")
        if tuple(next(r)) != HEAD:
            raise ManifestError(f"{path}: не тот заголовок")
        return [(p, int(s), h) for p, s, h in r]


def diff(want: list, now: list) -> list:
    """Перечень расхождений манифеста (want) с диском (now); пусто — совпало."""
    w, n, out = {p: (s, h) for p, s, h in want}, {p: (s, h) for p, s, h in now}, []
    for p in sorted(w):
        if p not in n:
            out.append(f"нет файла: {p}")
        elif w[p] != n[p]:
            out.append(f"изменён: {p} (размер {w[p][0]} → {n[p][0]}, sha256 {w[p][1][:12]} → {n[p][1][:12]})")
    out += [f"лишний файл (нет в манифесте): {p}" for p in sorted(set(n) - set(w))]
    return out


PARTS = (("`cells/` пять ступеней", "cells/"), ("`ostatki/` пять ступеней", "ostatki/"), ("`opora_k14/opora_lxc62g_h*`", "opora_k14/"), ("`gains/`", "gains/"), ("`matrica_234.parquet`", "matrica_234.parquet"),
         ("`ryady_x026/` (гибрид)", "ryady_x026/"), ("`ryady_x032/` (версия и опора без деревьев, X-032)", "ryady_x032/"), ("`period2/` (второй период)", "period2/"))


def render_md(text: str, rows: list) -> str:
    """Описание с числом файлов и таблицей состава из строк манифеста (руками числа не пишутся); файл вне `PARTS` — ManifestError."""
    table = [(name, [r for r in rows if r[0].startswith(pre)]) for name, pre in PARTS]
    if sum(len(x) for _, x in table) != len(rows):
        raise ManifestError("в манифесте есть файлы вне перечня частей описания (`PARTS`)")
    lines = ["| часть | файлов | байт |", "|---|---|---|"] + [f"| {n} | {len(x)} | {sum(r[1] for r in x)} |" for n, x in table]
    text = re.sub(r"(`, )\d+( файлов\.)", rf"\g<1>{len(rows)}\g<2>", text, count=1)
    return re.sub(r"\| часть \| файлов \| байт \|\n(?:\|.*\n)+", "\n".join(lines) + "\n", text, count=1)


def md_problems(path: Path = OUT) -> list:
    """Описание рядом с csv (то же имя, `.md`) устарело — число файлов или состав не по манифесту; нет описания — пусто."""
    md = path.with_suffix(".md")
    if not md.exists():
        return []
    t = md.read_text(encoding="utf-8")
    return [] if render_md(t, read_csv(path)) == t else [f"{md.name}: число файлов или состав не по манифесту ({len(read_csv(path))} файлов) — пересоберите `--write`"]


def check(base: Path = DIR, vybor: Path = VYBOR, path: Path = OUT) -> list:
    try:
        now = build(base, vybor)
    except ManifestError as e:
        return [f"состав не собрать: {e}"]
    return diff(read_csv(path), now) + md_problems(path)


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print(__doc__)
        return 2
    if argv == ["--write"]:
        rows = build()
        write_csv(rows)
        if OUT.with_suffix(".md").exists():
            OUT.with_suffix(".md").write_text(render_md(OUT.with_suffix(".md").read_text(encoding="utf-8"), rows), encoding="utf-8")
        print(f"записано {len(rows)} файлов, {sum(r[1] for r in rows)} байт: {OUT}")
        return 0
    bad = check()
    if bad:
        print(f"РАСХОЖДЕНИЙ: {len(bad)}")
        print("\n".join(bad[:SHOW]) + (f"\n… и ещё {len(bad) - SHOW}" if len(bad) > SHOW else ""))
        return 1
    print(f"совпали {len(read_csv())} файлов (манифест {OUT.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
