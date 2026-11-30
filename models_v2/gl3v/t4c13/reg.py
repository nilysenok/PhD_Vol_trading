"""Р8b-GIG, цикл 13 (архитектор Р8-ARHX): запись в реестр Г-пар просмотра (толкование (114)) — 61 пара, `T4/C13/C13_CARD.md` разд. 7.1.

  python3 -W ignore -m models_v2.gl3v.t4c13.reg --dry-run   (по умолчанию) печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4c13.reg --write     запись 61 строки `reg` (scope dev, роль diag) через `common/reestr.py` (под блокировкой); все отказы — до первой записи
  python3 -W ignore -m models_v2.gl3v.t4c13.reg --check     только чтение: все 61 пара на месте, sha совпали, чужих `T4C13*` и результатов нет

Ступени C13 не регистрируются (ниже MDE, Ж-324 п. 6, ARH13 разд. 9): в реестр идут только пары, просмотренные до регистрации, как в C8 и C12 (`T4C8H*.G`, `T4C12H*.G`): посчитаны скриптами `diag/`, рядов нет.
Отказ до записи: sha скриптов `diag/` не равны PIN G12 (`GATES_ARH13.md`); в карточке нет «61 пара»; пара не заявлена или дубль; любая пара уже зарегистрирована (повтор); в реестре есть `T4C13*` результаты; неизвестный флаг.
`code_sha` — sha256 скриптов `diag/` (имя + байты); `params_sha` — sha256 карточки, ARH13 и перечня id (№ 178: проверка — по своим строкам `T4C13*`)."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr

ROOT = reestr.ROOT
DOC = ROOT / "docs/otchety/gl3v/T4/C13"
DIAG = DOC / "diag"
PREFIX = "T4C13"
FLAGS = {"--write", "--dry-run", "--check"}
G_NOTE = "просмотр до регистрации, без счёта (114), цикл 13; посчитано диагностикой до регистрации (Р8-ARHX)"
POOL = ["or", "bp", "pit", "w10", "w20", "w33", "simp"]
# (скрипт, суффиксы id) по CARD разд. 7.1
GROUPS = {
    5: [("a2_pool.py", [f"POOL.{x}" for x in POOL]),
        ("a3_kernel.py", ["KM", "KI", "KL", "KML", "KT", "KMT", "KMI", "KMr", "KMb", "KMp"]),
        ("a4_stack.py", ["ST.F5c", "ST.F5cHG", "ST.F5cHS22", "ST.3H", "ST.COMP", "ST.HARC", "ST.GRU5", "ST.3HGRU"])],
    22: [("a2_pool.py", [f"POOL.{x}" for x in POOL + ["M22P5", "P5", "MPG"]]),
         ("a3_kernel.py", ["KM", "KMI", "KMr", "KMb", "KT", "KM5", "KMI5", "KMb5"]),
         ("a4_stack.py", ["ST.HS22", "ST.F5c", "ST.HG", "ST.3H", "ST.MPG", "ST.XLPG", "ST.GRU", "ST.3HGRU", "ST.HARC"]),
         ("a5_h22.py", ["HC22K", "JKa", "JKb", "JKc", "JKd", "JKe", "JKf", "JKb0", "JKbG"])],
}
N_PAIRS = 61


class Refusal(Exception):
    """Отказ регистрации до записи."""


def declared() -> list:
    """Заявленные пары (id, h, скрипт): h5 — 25, h22 — 36."""
    return [(f"{PREFIX}H{h}.G.{s}", h, script) for h in (5, 22) for script, ids in GROUPS[h] for s in ids]


def note_of(h: int, script: str) -> str:
    return f"{G_NOTE}; путь: docs/otchety/gl3v/T4/C13/diag/{script}; карточка C13_CARD.md разд. 7.1"


def g12_pin(doc: Path = DOC) -> dict:
    """PIN sha256 скриптов из блока G12 `GATES_ARH13.md`: {имя: sha}."""
    t = (doc / "GATES_ARH13.md").read_text(encoding="utf-8")
    block = t.split("## G12", 1)[1].split("\n## ", 1)[0]
    return {m.group(2): m.group(1) for m in re.finditer(r"^([0-9a-f]{64})  diag/(\S+\.py)$", block, re.M)}


def diag_sha(diag: Path = DIAG) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(diag.glob("*.py"))}


def pin_check(doc: Path = DOC) -> None:
    pin, now = g12_pin(doc), diag_sha(doc / "diag")
    if not pin or pin != now:
        bad = sorted(k for k in set(pin) | set(now) if pin.get(k) != now.get(k))
        raise Refusal(f"sha скриптов diag/ не равны PIN G12: {bad[:4]}")


def code_sha(diag: Path = DIAG) -> str:
    h = hashlib.sha256()
    for n, s in diag_sha(diag).items():
        h.update(f"{n}:{s}".encode())
    return h.hexdigest()


def params_sha(pairs: list, doc: Path = DOC) -> str:
    h = hashlib.sha256()
    for name in ("C13_CARD.md", "ARH13.md"):
        h.update(f"{name}:{hashlib.sha256((doc / name).read_bytes()).hexdigest()}".encode())
    for i, hh, sc in pairs:
        h.update(f"{i}:{hh}:{sc}".encode())
    return h.hexdigest()


def own_pairs(path: Path) -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX)}


def _checks(pairs: list, path: Path, doc: Path) -> None:
    if "61 пара" not in (doc / "C13_CARD.md").read_text(encoding="utf-8"):
        raise Refusal("в карточке C13 нет «61 пара»")
    if len(pairs) != len({(i, h) for i, h, _ in pairs}):
        raise Refusal("дубли пар в списке регистрации")
    decl = {(i, h) for i, h, _ in declared()}
    bad = [(i, h) for i, h, _ in pairs if (i, h) not in decl]
    if bad:
        raise Refusal(f"не заявлено в карточке C13: {bad[:3]}")
    if any(r["kind"] == "res" and r["id"].startswith(PREFIX) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4C13*: регистрация после счёта не допускается")
    done = own_pairs(path)
    if any((i, str(h)) in done for i, h, _ in pairs):
        raise reestr.RegistryError("часть Г-пар цикла 13 уже зарегистрирована: регистрация не повторяется")
    pin_check(doc)


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None, doc: Path = DOC) -> list:
    pairs = declared() if pairs is None else list(pairs)
    _checks(pairs, path, doc)                                               # все отказы — до первой записи
    sc, sp = code_sha(doc / "diag"), params_sha(pairs, doc)
    if dry:
        return pairs
    for i, h, script in pairs:
        reestr.register(i, "T4", "C13", "dev", sc, sp, note_of(h, script), path, h=h)
    return pairs


def check(path: Path = reestr.REESTR, doc: Path = DOC) -> list:
    """Только чтение. Список расхождений; пустой — сверка ок."""
    bad, decl = [], declared()
    rows = [r for r in reestr.read(path) if r["id"].startswith(PREFIX)]
    reg = {(r["id"], r["h"]): r for r in rows if r["kind"] == "reg"}
    if len(reg) != N_PAIRS or len(decl) != N_PAIRS:
        bad.append(f"пар в реестре {len(reg)}, заявлено {len(decl)}, ожидалось {N_PAIRS}")
    miss = [(i, h) for i, h, _ in decl if (i, str(h)) not in reg]
    extra = sorted(set(reg) - {(i, str(h)) for i, h, _ in decl})
    if miss:
        bad.append(f"нет в реестре: {miss[:3]}")
    if extra:
        bad.append(f"чужие строки T4C13*: {extra[:3]}")
    if any(r["kind"] != "reg" for r in rows):
        bad.append("в реестре есть не `reg` строки T4C13* (результаты)")
    try:
        pin_check(doc)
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
    print("пар:", len(out), {h: sum(1 for _, x, _ in out if x == h) for h in (5, 22)}, "записано" if "--write" in flags else "dry-run, без записи")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
