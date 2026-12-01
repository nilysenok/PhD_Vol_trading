"""Р8d-K1S: регистрация пар строгой замены K1s в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `ladder` (h1 — 9 пар, h5 — 11, h22 — 10, всего 30), id `T4K1SH{h}.<id>`.

  python3 -W ignore -m models_v2.gl3v.t4k1s.reg --dry-run   печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4k1s.reg --write     регистрация пар dev; все отказы — до первой записи
  python3 -W ignore -m models_v2.gl3v.t4k1s.reg --check     только чтение: пары на месте, sha совпали, чужих строк нет

Отказ до записи: пара не заявлена в `ladder`; дубли; любая пара уже зарегистрирована; в реестре уже есть результаты `T4K1SH*` (регистрация после счёта, № 174); sha входов не сошлись с PIN; нет `K1S_CARD.md`; неизвестный флаг.
N цикла — по своим строкам `T4K1SH*` scope dev (`n_own`, № 178, 215). Префикс `T4K1SH` не начинается с `T4K1H`, поэтому строки закрытого K1 (`T4K1H*`) и K1s не смешиваются.
`code_sha` — sha файлов расчётных модулей t4k1s (`CALC`, без слоёв `reg`, `run`, `rep`) и явного списка внешних файлов (`EXTERNAL`, включая используемые модули `t4k1`; № 217); `params_sha` — карточка K1s, карточка K1, свод, файлы сверки,
`corporate_actions.csv`, календари dev и full, PIN рядов базы."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1 import inp, reg as R0
from models_v2.gl3v.t4k1s import ladder as LD

PKG = Path(__file__).parent
ROOT = reestr.ROOT
DOC = R0.DOC
CARD = DOC / "K1S_CARD.md"
CALC = ("events", "ladder", "calc", "dec", "io")
EXTERNAL = tuple(R0.EXTERNAL) + tuple(f"models_v2/gl3v/t4k1/{m}.py" for m in ("events", "layer", "ctl", "inp", "ladder", "calc", "dec"))
PREFIX = "T4K1SH"
FLAGS = {"--write", "--dry-run", "--check"}


class Refusal(Exception):
    """Отказ регистрации до записи."""


def code_files() -> list:
    return [PKG / f"{m}.py" for m in CALC] + [ROOT / p for p in EXTERNAL]


def code_sha() -> str:
    h = hashlib.sha256()
    for p in code_files():
        h.update(f"{p.relative_to(ROOT)}:{p.read_bytes().hex()}".encode())
    return h.hexdigest()


def params_sha() -> str:
    fl = [CARD] + R0.input_files()
    miss = [p.name for p in fl if not p.exists()]
    if miss:
        raise Refusal(f"нет карточки K1s или входного файла: регистрация невозможна ({miss[:3]})")
    m = hashlib.sha256()
    for p in fl:
        m.update(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}".encode())
    for sc in ("dev", "full"):
        m.update(f"cal_{sc}:{hashlib.sha256(inp.calendar(sc).tobytes()).hexdigest()}".encode())
    for name, v in sorted(inp.PIN.items()):
        m.update(f"{name}:{v}".encode())
    return m.hexdigest()


def own_pairs(path: Path = reestr.REESTR, scope: str = "dev") -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX) and r["scope"] == scope}


def n_own(path: Path = reestr.REESTR) -> int:
    """N цикла K1s — пары dev `T4K1SH*` по своим строкам; full-пары (по принятым) в N dev не входят (№ 178)."""
    return len(own_pairs(path, "dev"))


def _check(pairs: list, path: Path) -> None:
    declared = {(a, str(b)) for a, b in LD.all_registered()}
    bad = [(i, h) for i, h in pairs if (i, str(h)) not in declared]
    if bad:
        raise Refusal(f"не заявлено в ladder K1s: {bad[:3]}")
    if len(set(pairs)) != len(pairs):
        raise Refusal("дубли пар в списке регистрации")
    if any(r["kind"] == "res" and r["id"].startswith(PREFIX) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4K1SH*: регистрация после счёта не допускается")
    done = own_pairs(path) | own_pairs(path, "full")
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("часть пар K1s уже зарегистрирована: регистрация не повторяется")


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None) -> list:
    pairs = LD.all_registered() if pairs is None else list(pairs)
    _check(pairs, path)
    try:
        inp.pin_check()
    except (inp.NotFrozen, FileNotFoundError) as e:
        raise Refusal(f"входы K1s не сходятся с PIN: регистрация невозможна ({e})") from e
    sp, sc = params_sha(), code_sha()                                        # все отказы — до первой записи
    if dry:
        return pairs
    for i, h in pairs:
        reestr.register(i, "T4", "K1S", "dev", sc, sp, LD.note_of(h, i[len(LD.PREFIX[h]):]), path, h=h)
    return pairs


def check(path: Path = reestr.REESTR) -> list:
    """Только чтение, по своим строкам `T4K1SH*`: все пары на месте, чужих нет, sha совпали. Пустой список — сверка ок."""
    rows = [r for r in reestr.read(path) if r["id"].startswith(PREFIX)]
    reg = {(r["id"], r["h"]): r for r in rows if r["kind"] == "reg" and r["scope"] == "dev"}
    want = {(i, str(h)) for i, h in LD.all_registered()}
    bad = []
    if set(reg) != want:
        bad.append(f"пары dev: нет {sorted(want - set(reg))[:3]}, лишнее {sorted(set(reg) - want)[:3]}")
    try:
        sc, sp = code_sha(), params_sha()
        if any(r["code_sha"] != sc or r["params_sha"] != sp for r in reg.values()):
            bad.append("code_sha или params_sha строк dev не совпали с текущими")
    except Refusal as e:
        bad.append(str(e))
    return bad


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-") and x != "-"]
    if set(flags) - FLAGS or len(set(flags)) != len(flags) or len(flags) != 1 or len(a) != 1:
        raise SystemExit(f"нужен ровно один из {sorted(FLAGS)}; иное — отказ без записи")
    if flags == ["--check"]:
        bad = check()
        print("ОТКАЗ: " + "; ".join(bad) if bad else "сверка ок")
        raise SystemExit(1 if bad else 0)
    return register(dry="--write" not in a)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out), {h: sum(1 for _, x in out if x == h) for h in LD.HS}, "N цикла K1s:", LD.n_pairs(), "code_sha", code_sha()[:12], "params_sha", params_sha()[:12])
