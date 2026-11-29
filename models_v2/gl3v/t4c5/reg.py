"""Р5-T4C5R: регистрация пар цикла 5 в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `ladder`.

  python3 -W ignore -m models_v2.gl3v.t4c5.reg                  сухой прогон (печатает пары, ничего не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c5.reg --write          регистрация пар dev; повтор и незаявленный id — отказ до записи
  python3 -W ignore -m models_v2.gl3v.t4c5.reg full <h> <цепочка|-> <Λ на B0|-> <Λ на F|-> [--write]   пары full (после dev)

K1, K1p, K2 не регистрируются (толкование (79), Г0.3). Неизвестный флаг — отказ без записи.
`params_sha` = sha256(карточки C5, FIX, файлы каналов цикла 4, свод Д8, календарь сессий); `code_sha` — модули пакета (без reg, run, rep*) и `t4c2/rule.py`.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c4 import fixarch as CH
from models_v2.gl3v.t4c5 import ladder as LD

PKG = Path(__file__).parent
ROOT = C2.ROOT
CARDS = ROOT / "docs/otchety/gl3v/T4/C5"
SVOD = ROOT / "docs/issledovaniya/div_sverka_svod.csv"
CAL = ROOT / "data/calendar/torgovye_dni_moex.csv"
EXTRA = (PKG.parent / "t4c2" / "rule.py", PKG.parent / "t4" / "c1_m10.py", PKG.parent / "t1c8" / "c8_level.py")
NOT_CODE = ("reg.py", "run.py")


class Refusal(Exception):
    """Отказ регистрации до записи."""


def card(h: int) -> Path:
    return CARDS / f"C5_CARD_h{h}.md"


def code_files() -> list:
    return sorted(p for p in PKG.glob("*.py") if p.name not in NOT_CODE and not p.name.startswith("rep"))


def code_sha() -> str:
    h = hashlib.sha256()
    for p in [*code_files(), *EXTRA]:
        h.update(f"{p.name}:{p.read_bytes().hex()}".encode())
    return h.hexdigest()


def inputs_of(hs: tuple = LD.HS) -> list:
    files = [SVOD, CAL] + [card(h) for h in hs] + [CH.fix_path(h) for h in hs]
    for h in hs:
        files += CH.channel_files(h)
    return sorted(set(files), key=CH.sort_key)


def params_sha(hs: tuple = LD.HS) -> str:
    fl = inputs_of(hs)
    if not all(p.exists() for p in fl):
        raise C2.NotFrozen(f"нет карточки C5, FIX, файла канала, свода или календаря: регистрация невозможна ({[p.name for p in fl if not p.exists()][:3]})")
    return hashlib.sha256("".join(f"{p.name}:{C2.sha_file(p)}" for p in fl).encode()).hexdigest()


def _check(pairs: list, allowed: set) -> None:
    bad = [i for i, _ in pairs if i not in allowed]
    if bad or any(i.split(".")[1].split(".")[0] in LD.DEFERRED for i, _ in pairs):
        raise Refusal(f"не заявлено в лестнице C5 или отложено (K1, K1p, K2): {bad[:3] or 'отложенный id'}")


def _write(pairs: list, scope: str, note: str, path: Path, dry: bool, sp: str, sc: str) -> list:
    if dry:
        return pairs
    done = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("часть пар цикла 5 уже зарегистрирована: регистрация не повторяется")
    for i, h in pairs:
        reestr.register(i, "T4", "C5", scope, sc, sp, f"{note}; {LD.status_of(h, i.split('.', 1)[1].removesuffix('.full'))}", path, h=h)
    return pairs


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None) -> list:
    for h in LD.HS:
        CH.check_versions(h)
        CH.check_manifest_ids(h)
    declared = LD.all_registered()
    pairs = declared if pairs is None else pairs
    _check(pairs, {i for i, _ in declared})
    return _write(pairs, "dev", "гибрид цикл 5 (шкала О), dev", path, dry, params_sha(), code_sha())


def register_full(h: int, chain: list, lam_b0: str | None, lam_f: str | None, path: Path = reestr.REESTR, dry: bool = True) -> list:
    pairs = [(i, h) for i in LD.full_ids(h, chain, lam_b0, lam_f)]
    return _write(pairs, "full", f"гибрид цикл 5 h{h}, full 2017–2025", path, dry, params_sha(), code_sha())


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-")]
    if set(flags) - {"--write"}:
        raise SystemExit(f"неизвестный флаг {sorted(set(flags) - {'--write'})}: отказ без записи")
    dry = "--write" not in a
    pos = [x for x in a if not x.startswith("-")]
    if pos[:1] == ["full"]:
        c = lambda s: None if s == "-" else s  # noqa: E731
        ch = [] if pos[2] == "-" else pos[2].split(",")
        return register_full(int(pos[1]), ch, c(pos[3]), c(pos[4]), dry=dry)
    if pos:
        raise SystemExit(f"неизвестный аргумент {pos}: отказ без записи")
    return register(dry=dry)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out))
