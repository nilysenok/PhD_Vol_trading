"""Р8-K1: регистрация пар ступени S-K1 в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `ladder` (h1 — 10 пар, h5 — 12, h22 — 11, всего 33).

  python3 -W ignore -m models_v2.gl3v.t4k1.reg --dry-run   печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4k1.reg --write     регистрация пар dev; все отказы — до первой записи

Отказ до записи: пара не заявлена в `ladder`; дубли; любая пара уже зарегистрирована; в реестре уже есть результаты `T4K1*` (регистрация после счёта, № 174); sha входов не сошлись с PIN; нет карточки `K1_CARD.md` (№ 13 карточки);
неизвестный флаг или аргумент. N цикла — по своим строкам `T4K1*` scope dev (`n_own`, № 178, 215), не по живому концу реестра.
`code_sha` — sha файлов расчётных модулей t4k1 (`CALC`, без слоёв `reg`, `run`, `rep*`) и явного списка внешних файлов (`EXTERNAL`, № 217): ↺ узкое замыкание вместо транзитивного — параллельные листы правят
`common/fix_h*.py` и `cov`, `pres`, `svod`, транзитивный хэш краснел бы от чужих правок; числа ступени зависят только от перечисленного. `params_sha` = sha256(карточка, свод, файлы сверки,
`corporate_actions.csv`, календари сессий dev и full, PIN рядов базы)."""
from __future__ import annotations

import glob
import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1 import events as E, inp, ladder as LD

PKG = Path(__file__).parent
ROOT = reestr.ROOT
DOC = ROOT / "docs/otchety/gl3v/T4/K1"
CALC = ("events", "layer", "ctl", "inp", "ladder", "calc", "dec", "io")
EXTERNAL = ("models_v2/gl3v/t4c5/events.py", "models_v2/gl3v/t4c5/px.py", "models_v2/gl3v/t4c2/rule.py", "models_v2/gl3v/t4c2/final.py", "models_v2/gl3v/t4/c1_data.py",
            "models_v2/gl3v/t4c9/stat9.py", "models_v2/gl3v/t4c10/stat10.py", "models_v2/gl3v/common/evalq.py", "models_v2/gl3v/common/m17.py", "models_v2/gl3v/common/data.py",
            "models_v2/gl3v/stat/core.py", "scripts/div_svod.py")
PREFIX = "T4K1H"   # не "T4K1": строки замены K1s (`T4K1SH*`, Ж-324/(133)) не должны попадать в N и сторож закрытого K1
FLAGS = {"--write", "--dry-run"}


class Refusal(Exception):
    """Отказ регистрации до записи."""


def code_files() -> list:
    return [PKG / f"{m}.py" for m in CALC] + [ROOT / p for p in EXTERNAL]


def code_sha() -> str:
    h = hashlib.sha256()
    for p in code_files():
        h.update(f"{p.relative_to(ROOT)}:{p.read_bytes().hex()}".encode())
    return h.hexdigest()


def input_files() -> list:
    sverka = sorted(glob.glob(str(ROOT / "docs/issledovaniya/*div_sverka*_*.csv")))
    return [DOC / "K1_CARD.md", E.EV.SVOD, *[Path(p) for p in sverka if Path(p) != Path(E.EV.SVOD)], E.CORP]


def params_sha() -> str:
    fl = input_files()
    miss = [p.name for p in fl if not p.exists()]
    if miss:
        raise Refusal(f"нет карточки K1 или входного файла: регистрация невозможна ({miss[:3]})")
    m = hashlib.sha256()
    for p in fl:
        m.update(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}".encode())
    for sc in ("dev", "full"):
        m.update(f"cal_{sc}:{hashlib.sha256(inp.calendar(sc).tobytes()).hexdigest()}".encode())
    for name, v in sorted(inp.PIN.items()):
        m.update(f"{name}:{v}".encode())
    return m.hexdigest()


def pin_check() -> None:
    try:
        inp.pin_check()
    except (inp.NotFrozen, FileNotFoundError) as e:
        raise Refusal(f"входы K1 не сходятся с PIN: регистрация невозможна ({e})") from e


def own_pairs(path: Path = reestr.REESTR, scope: str = "dev") -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX) and r["scope"] == scope}


def n_own(path: Path = reestr.REESTR) -> int:
    """N цикла — пары dev `T4K1*` по своим строкам; full-пары (по принятым) в N dev не входят (№ 178)."""
    return len(own_pairs(path, "dev"))


def _check(pairs: list, path: Path) -> None:
    declared = {(a, str(b)) for a, b in LD.all_registered()}
    bad = [(i, h) for i, h in pairs if (i, str(h)) not in declared]
    if bad:
        raise Refusal(f"не заявлено в ladder K1: {bad[:3]}")
    if len(set(pairs)) != len(pairs):
        raise Refusal("дубли пар в списке регистрации")
    if any(r["kind"] == "res" and r["id"].startswith(PREFIX) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4K1*: регистрация после счёта не допускается")
    done = own_pairs(path) | own_pairs(path, "full")
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("часть пар S-K1 уже зарегистрирована: регистрация не повторяется")


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None) -> list:
    pairs = LD.all_registered() if pairs is None else list(pairs)
    _check(pairs, path)
    pin_check()
    sp, sc = params_sha(), code_sha()                                        # все отказы — до первой записи
    if dry:
        return pairs
    for i, h in pairs:
        reestr.register(i, "T4", "K1", "dev", sc, sp, LD.note_of(h, i[len(LD.PREFIX[h]):]), path, h=h)
    return pairs


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-") and x != "-"]
    if set(flags) - FLAGS or len(set(flags)) != len(flags) or FLAGS <= set(flags):
        raise SystemExit(f"неизвестный или противоречивый флаг {sorted(flags)}: отказ без записи")
    pos = [x for x in a if x not in flags]
    if pos:
        raise SystemExit(f"неизвестный аргумент {pos}: отказ без записи")
    if not flags:
        raise SystemExit("нужен --dry-run или --write: отказ без записи")
    return register(dry="--write" not in a)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out), {h: sum(1 for _, x in out if x == h) for h in LD.HS}, "N цикла (dev):", LD.n_hypotheses(), "code_sha", code_sha()[:12], "params_sha", params_sha()[:12])
