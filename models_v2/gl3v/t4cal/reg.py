"""Р8d-K1S (кодер), лист Р8c-CAL: запись в реестр Г-пар просмотра календаря заранее известных событий (толкование (114)) — 306 пар, `T4/CAL/CAL_CARD.md` разд. 4.

  python3 -W ignore -m models_v2.gl3v.t4cal.reg --dry-run   (по умолчанию) печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4cal.reg --write     запись 306 строк `reg` (scope dev, роль diag) через `common/reestr.py` (под блокировкой); все отказы — до первой записи
  python3 -W ignore -m models_v2.gl3v.t4cal.reg --check     только чтение: все 306 пар на месте, sha совпали, чужих `T4CAL*` и результатов нет

Ступеней CAL нет, рядов `T4CAL*` нет: в реестр идут только пары, просмотренные до регистрации (как `T4C13H*.G`), посчитаны скриптами `diag/`.
Отказ до записи: sha256[:16] скрипта пары не равен `script_sha16` в `G_PAIRS_CAL.csv`; в карточке нет «306 пар»; дубль id; пара не из перечня; любая `T4CAL*` уже в реестре (повтор); в реестре есть результаты `T4CAL*`; неизвестный флаг.
`code_sha` — sha256 скриптов `diag/` (имя + байты); `params_sha` — sha256 карточки, `ARH_CAL.md` и перечня id (№ 178/215: `--check` — только по своим строкам `T4CAL*`)."""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr

ROOT = reestr.ROOT
DOC = ROOT / "docs/otchety/gl3v/T4/CAL"
PREFIX = "T4CAL"
FLAGS = {"--write", "--dry-run", "--check"}
N_PAIRS = 306
BY_H = {1: 73, 5: 118, 22: 115}
G_NOTE = "просмотр до регистрации, без счёта (114), лист Р8c-CAL"


class Refusal(Exception):
    """Отказ регистрации до записи."""


def declared(doc: Path = DOC) -> list:
    """Заявленные пары (id, h, путь скрипта, sha16 скрипта) из `G_PAIRS_CAL.csv`."""
    with open(doc / "G_PAIRS_CAL.csv", newline="", encoding="utf-8") as f:
        return [(r["id"], int(r["h"]), r["script"], r["script_sha16"]) for r in csv.DictReader(f)]


def note_of(script: str) -> str:
    return f"{G_NOTE}; путь: {script}; карточка CAL_CARD.md разд. 4"


def diag_sha(diag: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(diag.glob("*.py"))}


def script_check(pairs: list, doc: Path = DOC) -> None:
    """sha256[:16] скрипта каждой пары равен записанному в `G_PAIRS_CAL.csv` (скрипт — в каталоге `diag/` копии `doc`)."""
    bad = []
    for i, h, script, s16 in pairs:
        p = doc / "diag" / Path(script).name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()[:16] != s16:
            bad.append((i, Path(script).name))
    if bad:
        raise Refusal(f"sha скрипта пары не равен script_sha16: {bad[:3]} (всего {len(bad)})")


def code_sha(diag: Path) -> str:
    h = hashlib.sha256()
    for n, s in diag_sha(diag).items():
        h.update(f"{n}:{s}".encode())
    return h.hexdigest()


def params_sha(pairs: list, doc: Path = DOC) -> str:
    h = hashlib.sha256()
    for name in ("CAL_CARD.md", "ARH_CAL.md"):
        h.update(f"{name}:{hashlib.sha256((doc / name).read_bytes()).hexdigest()}".encode())
    for i, hh, sc, _ in pairs:
        h.update(f"{i}:{hh}:{sc}".encode())
    return h.hexdigest()


def own_pairs(path: Path) -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX)}


def _checks(pairs: list, path: Path, doc: Path) -> None:
    if f"{N_PAIRS} пар" not in (doc / "CAL_CARD.md").read_text(encoding="utf-8"):
        raise Refusal(f"в карточке CAL нет «{N_PAIRS} пар»")
    decl = declared(doc)
    if len(decl) != N_PAIRS or {h: sum(1 for _, x, _, _ in decl if x == h) for h in BY_H} != BY_H:
        raise Refusal(f"перечень G_PAIRS_CAL.csv не 306 пар (73/118/115): {len(decl)}")
    if len(decl) != len({i for i, _, _, _ in decl}):
        raise Refusal("дубли id в G_PAIRS_CAL.csv")
    if len(pairs) != len({(i, h) for i, h, _, _ in pairs}) or len({i for i, _, _, _ in pairs}) != len(pairs):
        raise Refusal("дубли пар в списке регистрации")
    known = {(i, h) for i, h, _, _ in decl}
    bad = [(i, h) for i, h, _, _ in pairs if (i, h) not in known]
    if bad:
        raise Refusal(f"не заявлено в G_PAIRS_CAL.csv: {bad[:3]}")
    if any(r["kind"] == "res" and r["id"].startswith(PREFIX) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4CAL*: регистрация после счёта не допускается")
    done = own_pairs(path)
    if any((i, str(h)) in done for i, h, _, _ in pairs):
        raise reestr.RegistryError("часть Г-пар CAL уже зарегистрирована: регистрация не повторяется")
    script_check(pairs, doc)


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None, doc: Path = DOC) -> list:
    pairs = declared(doc) if pairs is None else list(pairs)
    _checks(pairs, path, doc)                                               # все отказы — до первой записи
    sc, sp = code_sha(doc / "diag"), params_sha(declared(doc), doc)
    if dry:
        return pairs
    for i, h, script, _ in pairs:
        reestr.register(i, "T4", "CAL", "dev", sc, sp, note_of(script), path, h=h)
    return pairs


def check(path: Path = reestr.REESTR, doc: Path = DOC) -> list:
    """Только чтение. Список расхождений; пустой — сверка ок."""
    bad, decl = [], declared(doc)
    rows = [r for r in reestr.read(path) if r["id"].startswith(PREFIX)]
    reg = {(r["id"], r["h"]): r for r in rows if r["kind"] == "reg"}
    if len(reg) != N_PAIRS or len(decl) != N_PAIRS:
        bad.append(f"пар в реестре {len(reg)}, заявлено {len(decl)}, ожидалось {N_PAIRS}")
    miss = [(i, h) for i, h, _, _ in decl if (i, str(h)) not in reg]
    extra = sorted(set(reg) - {(i, str(h)) for i, h, _, _ in decl})
    if miss:
        bad.append(f"нет в реестре: {miss[:3]}")
    if extra:
        bad.append(f"чужие строки T4CAL*: {extra[:3]}")
    if any(r["kind"] != "reg" for r in rows):
        bad.append("в реестре есть не `reg` строки T4CAL* (результаты)")
    try:
        script_check(decl, doc)
        sc, sp = code_sha(doc / "diag"), params_sha(decl, doc)
        if any(r["code_sha"] != sc or r["params_sha"] != sp or r["scope"] != "dev" for r in reg.values()):
            bad.append("code_sha, params_sha или scope строк не совпали с текущими")
    except Refusal as e:
        bad.append(str(e))
    return bad


def main(a: list) -> int:
    flags = [x for x in a if x.startswith("-") and x != "-"]
    if set(flags) - FLAGS or len(set(flags)) != len(flags) or len(flags) > 1 or len(a) != len(flags):
        raise SystemExit(f"неизвестный или противоречивый аргумент {a}: отказ без записи")
    if flags == ["--check"]:
        bad = check()
        print("ОТКАЗ: " + "; ".join(bad) if bad else "сверка ок")
        return 1 if bad else 0
    out = register(dry="--write" not in flags)
    print("пар:", len(out), {h: sum(1 for _, x, _, _ in out if x == h) for h in BY_H}, "записано" if "--write" in flags else "dry-run, без записи")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
