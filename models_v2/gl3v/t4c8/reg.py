"""Р6-K8C, K8-3: регистрация пар цикла 8 в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `ladder` (h1 — 14, h5 — 11, h22 — 11 пар dev).

  python3 -W ignore -m models_v2.gl3v.t4c8.reg --dry-run   печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4c8.reg --write     регистрация пар dev; все отказы — до первой записи

Отказ до записи: пара не заявлена в лестнице; пара (или любая из пар) уже зарегистрирована; в реестре уже есть результаты `T4C8*` (регистрация после счёта, № 174);
sha входов K8-0 не сошлись с PIN (четыре единицы `t4c8.inputs.PIN_UNITS`, ряды ядра и каналов `t4c7.inputs.PIN`); нет карточек, скриптов Г-пар или файлов входов; неизвестный флаг.
Г-пары `T4C8H{h}.G` регистрируются задним числом: статус «диагностика, посчитано до регистрации (Р6-ARH8)» и путь скрипта `docs/otchety/gl3v/T4/C8/diag/d*.py`; входят в N Холма.
N цикла — по своим строкам `T4C8*` (`n_own`, № 178, 215), а не по концу реестра. `code_sha` — замыкание `t4c8`, `t4c7` (кроме reg, run*, rep*), `common/proc_r*.py`, `t4c2/rule.py` (№ 217).
`params_sha` = sha256(карточки C8, единицы B0/LIN/ANC, ряды ядра и каналов C7, скрипты Г-пар). Full-пары — лист K8-6."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c8 import inputs as I8
from models_v2.gl3v.t4c8 import ladder as LD

PKG = Path(__file__).parent
GL3V = PKG.parent
ROOT = reestr.ROOT
CARDS = ROOT / "docs/otchety/gl3v/T4/C8"
PKGS = (PKG, GL3V / "t4c7")
EXTRA = (*sorted((GL3V / "common").glob("proc_r*.py")), GL3V / "t4c2" / "rule.py")
NOT_CODE_PREFIX = ("reg", "run", "rep")
PREFIX = "T4C8"
FLAGS = {"--write", "--dry-run"}


class Refusal(Exception):
    """Отказ регистрации до записи."""


def code_files() -> list:
    return sorted(p for d in PKGS for p in d.glob("*.py") if not p.name.startswith(NOT_CODE_PREFIX))


def code_sha() -> str:
    h = hashlib.sha256()
    for p in [*code_files(), *EXTRA]:
        h.update(f"{p.parent.name}/{p.name}:{p.read_bytes().hex()}".encode())
    return h.hexdigest()


def pin_check() -> None:
    """Входы K8-0 против PIN: sha четырёх единиц и файлов рядов ядра и каналов. Любое расхождение — Refusal (до записи)."""
    from models_v2.gl3v.t4c7 import inputs as I7
    try:
        for name in I8.PIN_UNITS:
            I8.load_unit(name)
        for h in LD.HS:
            for s in (I7.CORE[h], I7.CHAN[h]["X"], I7.CHAN[h]["L"]):
                I7.verify(s)
    except (I8.NotFrozen, I7.NotFrozen, FileNotFoundError) as e:
        raise Refusal(f"входы K8-0 не сходятся с PIN: регистрация невозможна ({e})") from e


def inputs_of() -> list:
    from models_v2.gl3v.t4c7 import inputs as I7
    cards = [CARDS / f"C8_CARD_h{h}.md" for h in LD.HS]
    units = [I8.T4 / n for n in sorted(I8.PIN_UNITS)]
    series = [I7.ROOT / I7.R / rel for rel in sorted(I7.PIN)]
    diag = [ROOT / p for p in sorted({p for h in LD.HS for p in LD.g_paths(h)})]
    return cards + units + series + diag


def params_sha() -> str:
    fl = inputs_of()
    miss = [p.name for p in fl if not p.exists()]
    if miss:
        raise Refusal(f"нет карточки C8, единицы, ряда, канала или скрипта Г-пары: регистрация невозможна ({miss[:3]})")
    return hashlib.sha256("".join(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in fl).encode()).hexdigest()


def own_pairs(path: Path = reestr.REESTR) -> set:
    """Зарегистрированные пары цикла 8 (kind = reg, id с префиксом `T4C8`)."""
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX)}


def n_own(path: Path = reestr.REESTR) -> int:
    return len(own_pairs(path))


def _check(pairs: list, path: Path) -> None:
    declared = set(LD.all_registered())
    bad = [(i, h) for i, h in pairs if (i, h) not in declared]
    if bad:
        raise Refusal(f"не заявлено в лестнице C8: {bad[:3]}")
    if len(set(pairs)) != len(pairs):
        raise Refusal("дубли пар в списке регистрации")
    if any(r["kind"] == "res" and r["id"].startswith(PREFIX) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4C8*: регистрация после счёта не допускается")
    done = own_pairs(path)
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("часть пар цикла 8 уже зарегистрирована: регистрация не повторяется")


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None) -> list:
    pairs = LD.all_registered() if pairs is None else list(pairs)
    _check(pairs, path)
    pin_check()
    sp, sc = params_sha(), code_sha()                                       # все отказы — до первой записи
    if dry:
        return pairs
    for i, h in pairs:
        reestr.register(i, "T4", "C8", "dev", sc, sp, LD.note_of(h, LD.base_id(h, i)), path, h=h)
    return pairs


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-") and x != "-"]
    if set(flags) - FLAGS or len(set(flags)) != len(flags) or FLAGS <= set(flags):
        raise SystemExit(f"неизвестный или противоречивый флаг {sorted(flags)}: отказ без записи")
    pos = [x for x in a if x not in flags]
    if pos:
        raise SystemExit(f"неизвестный аргумент {pos} (full — лист K8-6): отказ без записи")
    if not flags:
        raise SystemExit("нужен --dry-run или --write: отказ без записи")
    return register(dry="--write" not in a)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out), {h: sum(1 for _, x in out if x == h) for h in LD.HS}, "code_sha", code_sha()[:12], "params_sha", params_sha()[:12])
