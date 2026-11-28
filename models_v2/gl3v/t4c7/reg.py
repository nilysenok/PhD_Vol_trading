"""Р5-C7E, K7-10: регистрация пар цикла 7 в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `ladder` (h1 — 18, h5 — 17, h22 — 12 пар dev).

  python3 -W ignore -m models_v2.gl3v.t4c7.reg            сухой прогон (печатает пары, ничего не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c7.reg --write    регистрация пар dev; всё ниже — отказ ДО записи

Отказ до записи: пара не заявлена в лестнице; K1, K1p (отложены, (79)); пара уже зарегистрирована; в реестре уже есть результаты `T4C7*` (регистрация после счёта, № 174);
нет входов для `params_sha`; неизвестный флаг или аргумент. N цикла — по своим строкам `T4C7*` (`n_own`, № 178, 215), а не по концу реестра. Пары full — лист K7-13.
`params_sha` = sha256(карточки C7, ряды ядра, X и L (`inputs.PIN`), ряды B0 цикла 5, склад M10, файл разложения c, p, u). `code_sha` — модули пакета `t4c7` (кроме reg, run, rep*),
`common/proc_r*.py` и `t4c2/rule.py` (№ 217). Регистрировать после того, как код счёта (K7-11) лежит в пакете: его файлы входят в хэш."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c7 import ladder as LD

PKG = Path(__file__).parent
GL3V = PKG.parent
ROOT = reestr.ROOT
CARDS = ROOT / "docs/otchety/gl3v/T4/C7"
OUT = ROOT / "data/regen/gl3v/T4"
EXTRA = (*sorted((GL3V / "common").glob("proc_r*.py")), GL3V / "t4c2" / "rule.py")
NOT_CODE = ("reg.py", "run.py", "run_full.py")
PREFIX = "T4C7"


class Refusal(Exception):
    """Отказ регистрации до записи."""


def code_files() -> list:
    return sorted(p for p in PKG.glob("*.py") if p.name not in NOT_CODE and not p.name.startswith("rep"))


def code_sha() -> str:
    h = hashlib.sha256()
    for p in [*code_files(), *EXTRA]:
        h.update(f"{p.name}:{p.read_bytes().hex()}".encode())
    return h.hexdigest()


def inputs_of() -> list:
    from models_v2.gl3v.t4 import c1_m10 as M
    from models_v2.gl3v.t4c7 import inputs as I
    files = [CARDS / f"C7_CARD_h{h}.md" for h in LD.HS] + [I.ROOT / I.R / rel for rel in sorted(I.PIN)] + [M.OUT, OUT / "C7_cp.parquet", OUT / "C7_cp_days.parquet"]
    return files + [OUT / f"T4C5H{h}.{k}_h{h}{s}.pkl" for h in LD.HS for k, s in (("unit", "_O"), ("full_in", ""))]


def params_sha() -> str:
    fl = inputs_of()
    miss = [p.name for p in fl if not p.exists()]
    if miss:
        raise Refusal(f"нет карточки C7, ряда ядра, канала, B0 цикла 5, склада или файла разложения: регистрация невозможна ({miss[:3]})")
    return hashlib.sha256("".join(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in fl).encode()).hexdigest()


def own_pairs(path: Path = reestr.REESTR) -> set:
    """Зарегистрированные пары цикла 7 (kind = reg, id с префиксом `T4C7`)."""
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX)}


def n_own(path: Path = reestr.REESTR) -> int:
    return len(own_pairs(path))


def _check(pairs: list, path: Path) -> None:
    declared = set(LD.all_registered())
    bad = [(i, h) for i, h in pairs if (i, h) not in declared]
    if bad:
        deferred = any(i.split(".", 1)[-1].split(".")[0] in LD.DEFERRED for i, _ in bad)
        raise Refusal(("отложено (K1, K1p, (79)): " if deferred else "не заявлено в лестнице C7: ") + str(bad[:3]))
    if any(r["kind"] == "res" and r["id"].startswith(PREFIX) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4C7*: регистрация после счёта не допускается")
    done = own_pairs(path)
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("часть пар цикла 7 уже зарегистрирована: регистрация не повторяется")


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None) -> list:
    pairs = LD.all_registered() if pairs is None else list(pairs)
    _check(pairs, path)
    if dry:
        return pairs
    sp, sc = params_sha(), code_sha()                                       # все отказы — до первой записи
    for i, h in pairs:
        reestr.register(i, "T4", "C7", "dev", sc, sp, f"гибрид цикл 7 (шкала О), dev; {LD.note_of(h, i[len(LD.PREFIX[h]):])}", path, h=h)
    return pairs


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-") and x != "-"]
    if set(flags) - {"--write"}:
        raise SystemExit(f"неизвестный флаг {sorted(set(flags) - {'--write'})}: отказ без записи")
    pos = [x for x in a if x not in flags]
    if pos:
        raise SystemExit(f"неизвестный аргумент {pos} (full — лист K7-13): отказ без записи")
    return register(dry="--write" not in a)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out))
