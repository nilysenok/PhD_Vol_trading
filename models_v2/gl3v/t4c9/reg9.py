"""Р7-K9, K9-3: регистрация пар цикла 9 в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `ladder9` (h1 — 7, h5 — 12, h22 — 8 пар dev, всего 27).

  python3 -W ignore -m models_v2.gl3v.t4c9.reg9 --dry-run   печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4c9.reg9 --write     регистрация 27 пар dev; все отказы — до первой записи

Отказ до записи: пара не заявлена в лестнице; дубли; любая пара уже зарегистрирована; в реестре уже есть результаты `T4C9*` (регистрация после счёта, № 174); sha входов C8 не сошлись с PIN;
нет карточек или скриптов Г-пар; неизвестный флаг. Г-пары `T4C9H{h}.G` регистрируются задним числом: «диагностика, посчитано до регистрации (Р7-ARH9)», путь скрипта и описание; входят в N.
N цикла — по своим строкам `T4C9*` (`n_own`, № 178, 215), а не по концу реестра. `code_sha` — замыкание импортов расчётных модулей t4c9 внутри `models_v2/gl3v` (№ 217; слои ввода-вывода
`reg9`, `run9`, `rep9`, `full9` в замыкание не входят); `params_sha` = sha256(карточки C9, ARH9, PIN-sha рядов C8, скрипты Г-пар)."""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c9 import kadr9 as K, ladder9 as LD

PKG = Path(__file__).parent
GL3V = PKG.parent
ROOT = reestr.ROOT
DOC = ROOT / "docs/otchety/gl3v/T4/C9"
CALC = ("kadr9", "ladder9", "stupeni", "procr9", "stat9", "perm9", "calc9")      # расчётные модули; слои ввода-вывода — вне замыкания
PREFIX = "T4C9"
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
    """Замыкание импортов внутри `models_v2/gl3v` от расчётных модулей t4c9 (файлы, по возрастанию пути)."""
    todo = [f"models_v2.gl3v.t4c9.{m}" for m in entries]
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


def pin_check() -> None:
    try:
        for name in K.PIN:
            K.pinned(name)
    except (K.NotFrozen, FileNotFoundError) as e:
        raise Refusal(f"входы C8 не сходятся с PIN: регистрация невозможна ({e})") from e


def inputs_of() -> list:
    cards = [DOC / f"C9_CARD_h{h}.md" for h in LD.HS] + [DOC / "ARH9.md"]
    diag = [ROOT / p for p in sorted({p for h in LD.HS for p in LD.g_paths(h)})]
    return cards + diag


def params_sha() -> str:
    fl = inputs_of()
    miss = [p.name for p in fl if not p.exists()]
    if miss:
        raise Refusal(f"нет карточки C9, ARH9 или скрипта Г-пары: регистрация невозможна ({miss[:3]})")
    m = hashlib.sha256()
    for p in fl:
        m.update(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}".encode())
    for name in sorted(K.PIN):
        m.update(f"{name}:{K.PIN[name]}".encode())
    return m.hexdigest()


def own_pairs(path: Path = reestr.REESTR, scope: str = "dev") -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX) and r["scope"] == scope}


def n_own(path: Path = reestr.REESTR) -> int:
    """Число пар `T4C9*` (dev и full) — N цикла по своим строкам, не по живому концу реестра."""
    return len({(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX)})


def _check(pairs: list, path: Path) -> None:
    declared = set(LD.all_registered())
    bad = [(i, h) for i, h in pairs if (i, str(h)) not in {(a, str(b)) for a, b in declared}]
    if bad:
        raise Refusal(f"не заявлено в лестнице C9: {bad[:3]}")
    if len(set(pairs)) != len(pairs):
        raise Refusal("дубли пар в списке регистрации")
    if any(r["kind"] == "res" and r["id"].startswith(PREFIX) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4C9*: регистрация после счёта не допускается")
    done = {(i, h) for i, h in own_pairs(path)} | {(i, h) for i, h in own_pairs(path, "full")}
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("часть пар цикла 9 уже зарегистрирована: регистрация не повторяется")


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None) -> list:
    pairs = LD.all_registered() if pairs is None else list(pairs)
    _check(pairs, path)
    pin_check()
    sp, sc = params_sha(), code_sha()                                       # все отказы — до первой записи
    if dry:
        return pairs
    for i, h in pairs:
        reestr.register(i, "T4", "C9", "dev", sc, sp, LD.note_of(h, LD.base_id(h, i)), path, h=h)
    return pairs


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-") and x != "-"]
    if set(flags) - FLAGS or len(set(flags)) != len(flags) or FLAGS <= set(flags):
        raise SystemExit(f"неизвестный или противоречивый флаг {sorted(flags)}: отказ без записи")
    pos = [x for x in a if x not in flags]
    if pos:
        raise SystemExit(f"неизвестный аргумент {pos} (full — `full9`): отказ без записи")
    if not flags:
        raise SystemExit("нужен --dry-run или --write: отказ без записи")
    return register(dry="--write" not in a)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out), {h: sum(1 for _, x in out if x == h) for h in LD.HS}, "code_sha", code_sha()[:12], "params_sha", params_sha()[:12])
