"""Р7-K11A, K11A-2: регистрация пар цикла 11А h1 в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `ladder11a` (14 пар dev: B0, HGN, HGNp, HGt, HGtm, HGtS, A3N, A3Np, A3, INL, C1k, C2k, F, G).

  python3 -W ignore -m models_v2.gl3v.t4c11a.reg11a --dry-run   печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4c11a.reg11a --write     регистрация 14 пар dev; все отказы — до первой записи

Отказ до записи: пара не заявлена в лестнице; дубли; любая пара уже зарегистрирована (dev или full); в реестре уже есть результаты `T4C11A*`; ряд единицы уже записан (регистрация после счёта, № 174);
sha входов не сошлись с PIN; нет карточки, архитектуры, скриптов Г-пары или вердикта Р7-VC10 «воспроизведены побитно» (при его отсутствии база по карточке — HH½: регистрация иная, не эта); неизвестный флаг.
Г-пара `T4C11AH1.G` регистрируется задним числом: «диагностика, посчитано до регистрации (Р7-ARH-A)», пути скриптов и описание; в N Холма цикла не входит (как B0 и C2k). N цикла — по своим строкам `T4C11A*` (`n_own`, № 178, 215).
`code_sha` — замыкание импортов расчётных модулей t4c11a внутри `models_v2/gl3v` (№ 217; слои `reg11a`, `run11a`, `io11a`, `rep11a`, `repf11a`, `full11a` в замыкание не входят); `params_sha` = sha256(карточка C11, ARH11_A, VERIFY_C10, PIN-sha входов, скрипты Г-пары и общие модули диагностик)."""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c11a import io11a as IO, kadr11a as K, ladder11a as LD

PKG = Path(__file__).parent
ROOT = reestr.ROOT
DOC = ROOT / "docs/otchety/gl3v/T4/C11/A"
CALC = ("kadr11a", "ladder11a", "snorm11a", "walk11a", "ser11a", "calc11a")
PREFIX = "T4C11A"
FLAGS = {"--write", "--dry-run"}
VERDICT_FILE = ROOT / "docs/otchety/gl3v/VERIFY_C10.md"
VERDICT_MARK = "воспроизведены побитно"
COMMON_DIAG = ("docs/otchety/gl3v/T4/C10/diag/c10_common.py", "docs/otchety/gl3v/T4/C10/diag/e1_resid.py", "docs/otchety/gl3v/T4/C9/diag/c9_common.py")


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
    """Замыкание импортов внутри `models_v2/gl3v` от расчётных модулей t4c11a (файлы, по возрастанию пути)."""
    todo = [f"models_v2.gl3v.t4c11a.{m}" for m in entries]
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
        K.pin_check()
    except (K.NotFrozen, K.K.NotFrozen, K.K9.NotFrozen, FileNotFoundError) as e:
        raise Refusal(f"входы C11А не сходятся с PIN: регистрация невозможна ({e})") from e


def verdict_check() -> None:
    if not VERDICT_FILE.exists() or VERDICT_MARK not in VERDICT_FILE.read_text(encoding="utf-8"):
        raise Refusal(f"нет вердикта Р7-VC10 «{VERDICT_MARK}» в {VERDICT_FILE.name}: база B0 по карточке — HH½, регистрация с B0 = HG невозможна")


def inputs_of() -> list:
    cards = [DOC / "C11_CARD_h1.md", DOC / "ARH11_A.md", VERDICT_FILE]
    return cards + [ROOT / p for p in sorted(set(LD.g_paths()) | set(COMMON_DIAG))]


def params_sha() -> str:
    fl = inputs_of()
    miss = [p.name for p in fl if not p.exists()]
    if miss:
        raise Refusal(f"нет карточки C11, ARH11_A, VERIFY_C10 или скрипта Г-пары: регистрация невозможна ({miss[:3]})")
    m = hashlib.sha256()
    for p in fl:
        m.update(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}".encode())
    for name, v in sorted(K.all_pins().items()):
        m.update(f"{name}:{v}".encode())
    return m.hexdigest()


def own_pairs(path: Path = reestr.REESTR, scope: str = "dev") -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX) and r["scope"] == scope}


def n_own(path: Path = reestr.REESTR) -> int:
    """Число пар `T4C11A*` (dev и full) — по своим строкам, не по живому концу реестра."""
    return len({(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX)})


def _check(pairs: list, path: Path, out: Path = IO.OUT) -> None:
    declared = {(a, str(b)) for a, b in LD.all_registered()}
    bad = [(i, h) for i, h in pairs if (i, str(h)) not in declared]
    if bad:
        raise Refusal(f"не заявлено в лестнице C11А: {bad[:3]}")
    if len(set(pairs)) != len(pairs):
        raise Refusal("дубли пар в списке регистрации")
    if any(r["kind"] == "res" and r["id"].startswith(PREFIX) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4C11A*: регистрация после счёта не допускается")
    if IO.unit_path(out).exists():
        raise Refusal(f"{IO.unit_path(out).name} уже есть: ряд посчитан, регистрация после счёта не допускается")
    done = own_pairs(path) | own_pairs(path, "full")
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("часть пар цикла 11А уже зарегистрирована: регистрация не повторяется")


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None, out: Path = IO.OUT) -> list:
    pairs = LD.all_registered() if pairs is None else list(pairs)
    _check(pairs, path, out)
    pin_check()
    verdict_check()
    sp, sc = params_sha(), code_sha()                                       # все отказы — до первой записи
    if dry:
        return pairs
    for i, h in pairs:
        reestr.register(i, "T4", "C11A", "dev", sc, sp, LD.note_of(LD.base_id(i)), path, h=h)
    return pairs


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-") and x != "-"]
    if set(flags) - FLAGS or len(set(flags)) != len(flags) or FLAGS <= set(flags):
        raise SystemExit(f"неизвестный или противоречивый флаг {sorted(flags)}: отказ без записи")
    pos = [x for x in a if x not in flags]
    if pos:
        raise SystemExit(f"неизвестный аргумент {pos} (full — `full11a`): отказ без записи")
    if not flags:
        raise SystemExit("нужен --dry-run или --write: отказ без записи")
    return register(dry="--write" not in a)


if __name__ == "__main__":
    res = main(sys.argv[1:])
    for i, h in res:
        print(i, h)
    print("пар:", len(res), "code_sha", code_sha()[:12], "params_sha", params_sha()[:12])
