"""Р7-C12, K12-3: регистрация пар цикла 12 в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `ladder12` (h1 — 9, h5 — 3, h22 — 4 пары dev, всего 16; в N цикла 13 — без трёх B0).

  python3 -W ignore -m models_v2.gl3v.t4c12.reg12 --dry-run   печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4c12.reg12 --write     регистрация 16 пар dev; все отказы — до первой записи

Отказ до записи: пара не заявлена в лестнице; дубли; любая пара уже зарегистрирована; в реестре уже есть результаты `T4C12*` (регистрация после счёта, № 174); sha входов не сошлись с PIN; нет карточек или скриптов Г-пар;
неизвестный флаг. Г-пары `T4C12H{h}.G` — задним числом («диагностика, посчитано до регистрации (Р7-ARH12)»). N цикла — по своим строкам `T4C12*` (`n_own`, № 178, 215). `code_sha` — замыкание импортов расчётных
модулей t4c12 внутри `models_v2/gl3v` (№ 217; слои `reg12`, `run12`, `rep12`, `full12`, `repf12` в замыкание не входят); `params_sha` = sha256(карточка, ARH12, PIN-sha входов, скрипты Г-пар и общий модуль)."""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c12 import kadr12 as K, ladder12 as LD, r9in

PKG = Path(__file__).parent
ROOT = reestr.ROOT
DOC = ROOT / "docs/otchety/gl3v/T4/C12"
CALC = ("kadr12", "ladder12", "r9in", "walk12", "ser12", "stat12", "calc12")
PREFIX = "T4C12"
FLAGS = {"--write", "--dry-run"}


class Refusal(Exception):
    """Отказ регистрации до записи."""


def _imports(path: Path) -> set:
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("models_v2.gl3v"):
            out.add(n.module)
            out |= {f"{n.module}.{a.name}" for a in n.names}
        elif isinstance(n, ast.Import):
            out |= {a.name for a in n.names if a.name.startswith("models_v2.gl3v")}
    return out


def _file(mod: str) -> Path | None:
    p = ROOT / (mod.replace(".", "/") + ".py")
    return p if p.exists() else None


def closure(entries=CALC) -> list:
    """Замыкание импортов внутри `models_v2/gl3v` от расчётных модулей t4c12 (файлы, по возрастанию пути)."""
    todo = [f"models_v2.gl3v.t4c12.{m}" for m in entries]
    seen: dict = {}
    while todo:
        m = todo.pop()
        f = _file(m)
        if f is None or f in seen:
            continue
        seen[f] = m
        todo += sorted(_imports(f))
    return sorted(seen)


def code_sha() -> str:
    h = hashlib.sha256()
    for p in closure():
        h.update(f"{p.relative_to(ROOT)}:{p.read_bytes().hex()}".encode())
    return h.hexdigest()


def all_pins() -> dict:
    return dict(K.PIN) | {"c8:" + k: v for k, v in K.K9.PIN.items()} | {"c10:" + k: v for k, v in K.K10.PIN.items()} | {"r9:" + k: v for k, v in r9in.PIN.items()}


def pin_check() -> None:
    try:
        K.pin_check()
    except (K.NotFrozen, r9in.NotFrozen, FileNotFoundError) as e:
        raise Refusal(f"входы C12 не сходятся с PIN: регистрация невозможна ({e})") from e


def inputs_of() -> list:
    cards = [DOC / "C12_CARD.md", DOC / "ARH12.md"]
    diag = [ROOT / p for p in sorted({*LD.g_paths(), *(f"{LD.DIAG_DIR}/{s}" for s in LD.COMMON_SCRIPTS)})]
    return cards + diag


def params_sha() -> str:
    fl = inputs_of()
    miss = [p.name for p in fl if not p.exists()]
    if miss:
        raise Refusal(f"нет карточки C12, ARH12 или скрипта Г-пары: регистрация невозможна ({miss[:3]})")
    m = hashlib.sha256()
    for p in fl:
        m.update(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}".encode())
    for name, v in sorted(all_pins().items()):
        m.update(f"{name}:{v}".encode())
    return m.hexdigest()


def own_pairs(path: Path = reestr.REESTR, scope: str = "dev") -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX) and r["scope"] == scope}


def n_own(path: Path = reestr.REESTR) -> int:
    """N цикла 12 — пары dev `T4C12*` без B0, по своим строкам, не по живому концу реестра; full-пары (по принятым) в N dev не входят (класс № 178)."""
    return len({(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith(PREFIX) and not r["id"].endswith(".B0")})


def _check(pairs: list, path: Path) -> None:
    declared = {(a, str(b)) for a, b in LD.all_registered()}
    bad = [(i, h) for i, h in pairs if (i, str(h)) not in declared]
    if bad:
        raise Refusal(f"не заявлено в лестнице C12: {bad[:3]}")
    if len(set(pairs)) != len(pairs):
        raise Refusal("дубли пар в списке регистрации")
    if any(r["kind"] == "res" and r["id"].startswith(PREFIX) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4C12*: регистрация после счёта не допускается")
    done = own_pairs(path) | own_pairs(path, "full")
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("часть пар цикла 12 уже зарегистрирована: регистрация не повторяется")


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None) -> list:
    pairs = LD.all_registered() if pairs is None else list(pairs)
    _check(pairs, path)
    pin_check()
    sp, sc = params_sha(), code_sha()                                       # все отказы — до первой записи
    if dry:
        return pairs
    for i, h in pairs:
        reestr.register(i, "T4", "C12", "dev", sc, sp, LD.note_of(h, LD.base_id(h, i)), path, h=h)
    return pairs


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-") and x != "-"]
    if set(flags) - FLAGS or len(set(flags)) != len(flags) or FLAGS <= set(flags):
        raise SystemExit(f"неизвестный или противоречивый флаг {sorted(flags)}: отказ без записи")
    pos = [x for x in a if x not in flags]
    if pos:
        raise SystemExit(f"неизвестный аргумент {pos} (full — `full12`): отказ без записи")
    if not flags:
        raise SystemExit("нужен --dry-run или --write: отказ без записи")
    return register(dry="--write" not in a)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out), {h: sum(1 for _, x in out if x == h) for h in LD.HS}, "N (без B0):", LD.n_comparisons(), "code_sha", code_sha()[:12], "params_sha", params_sha()[:12])
