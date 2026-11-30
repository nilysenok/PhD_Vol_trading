"""Р8-ABL, лист ABL-7: регистрация пар абляции в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `ladder` (dev: h1 — 24, h5 — 10, h22 — 8 пар, всего 42, из них BASE — опора, в N не входит; full — те же 42 с суффиксом `.full`).

  python3 -W ignore -m models_v2.gl3v.t4abl.reg --dry-run [--scope dev|full]   печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4abl.reg --write [--scope dev|full]     регистрация; все отказы — до первой записи

Отказ до записи: пара не заявлена; дубли; любая пара уже зарегистрирована; в реестре уже есть результаты `T4ABL*` соответствующего окна (регистрация после счёта, № 174); sha входов не сошлись с PIN; нет карточки; неизвестный флаг.
N цикла — по своим строкам `T4ABL*` dev без BASE (`n_own`, № 178, 215). `code_sha` — замыкание импортов расчётных модулей t4abl внутри `models_v2/gl3v` (№ 217; слои `reg`, `run`, `full`, `rep`, `ioabl` в замыкание не входят);
`params_sha` = sha256(карточка, PIN-sha входов, sha снимка R10 для значимости)."""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4abl import frames as FR, ioabl as IOA, ladder as LD
from models_v2.gl3v.t4c12 import reg12 as RG12

PKG = Path(__file__).parent
ROOT = reestr.ROOT
DOC = ROOT / "docs/otchety/gl3v/T4/ABL"
CALC = ("ladder", "frames", "vars", "judge", "calc", "sig")
PREFIX = "T4ABL"
FLAGS = {"--write", "--dry-run"}
SIG_INPUTS = ("docs/otchety/gl3v/STAT/R10_ZNACH.csv", "docs/otchety/gl3v/STAT/INPUTS/final_FIX.json")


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
    todo = [f"models_v2.gl3v.t4abl.{m}" for m in entries]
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
    return RG12.all_pins() | {"abl:" + k: v for k, v in FR.PIN.items()}


def pin_check() -> None:
    try:
        RG12.pin_check()
        FR.pin_check()
    except (FR.NotFrozen, RG12.Refusal, FileNotFoundError) as e:
        raise Refusal(f"входы абляции не сходятся с PIN: регистрация невозможна ({e})") from e


def params_sha(scope: str = "dev") -> str:
    """full: добавляются sha единиц dev (состав JOINT h1 и классы вариантов зависят от dev); единиц нет — отказ."""
    card = DOC / "ABL_CARD.md"
    if not card.exists():
        raise Refusal("нет карточки ABL_CARD.md: регистрация невозможна")
    m = hashlib.sha256()
    m.update(f"{card.name}:{hashlib.sha256(card.read_bytes()).hexdigest()}".encode())
    if scope == "full":
        for h in LD.HS:
            p = IOA.unit_path(h)
            if not p.exists():
                raise Refusal(f"нет {p.name}: full регистрируется после счёта dev")
            m.update(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}".encode())
    for name, v in sorted(all_pins().items()):
        m.update(f"{name}:{v}".encode())
    for rel in SIG_INPUTS:
        m.update(f"{rel}:{hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()}".encode())
    return m.hexdigest()


def own_pairs(path: Path = reestr.REESTR, scope: str = "dev") -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(PREFIX) and r["scope"] == scope}


def n_own(path: Path = reestr.REESTR) -> int:
    """N цикла — пары dev `T4ABL*` без BASE по своим строкам (не по живому концу реестра, № 178)."""
    return len({(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith(PREFIX) and not r["id"].endswith(".BASE")})


def _check(pairs: list, scope: str, path: Path) -> None:
    declared = {(a, str(b)) for a, b in LD.all_registered(scope)}
    bad = [(i, h) for i, h in pairs if (i, str(h)) not in declared]
    if bad:
        raise Refusal(f"не заявлено в перечне абляции: {bad[:3]}")
    if len(set(pairs)) != len(pairs):
        raise Refusal("дубли пар в списке регистрации")
    rows = reestr.read(path)
    if any(r["kind"] == "res" and r["id"].startswith(PREFIX) and r["scope"] == scope for r in rows):
        raise Refusal(f"в реестре уже есть результаты T4ABL* окна {scope}: регистрация после счёта не допускается")
    if any((i, str(h)) in own_pairs(path, scope) for i, h in pairs):
        raise reestr.RegistryError("часть пар абляции уже зарегистрирована: регистрация не повторяется")


def register(path: Path = reestr.REESTR, dry: bool = True, scope: str = "dev", pairs: list | None = None) -> list:
    pairs = LD.all_registered(scope) if pairs is None else list(pairs)
    _check(pairs, scope, path)
    pin_check()
    sp, sc = params_sha(scope), code_sha()                                 # все отказы — до первой записи
    if dry:
        return pairs
    for i, h in pairs:
        reestr.register(i, "T4", "ABL", scope, sc, sp, LD.note_of(h, i.split(".", 1)[1].removesuffix(".full"), scope == "full"), path, h=h)
    return pairs


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-") and x not in ("dev", "full")]
    scope = "dev"
    if "--scope" in a:
        i = a.index("--scope")
        if i + 1 >= len(a) or a[i + 1] not in ("dev", "full"):
            raise SystemExit("--scope: dev или full; отказ без записи")
        scope = a[i + 1]
        a = a[:i] + a[i + 2:]
    flags = [x for x in a if x.startswith("-")]
    if set(flags) - FLAGS or len(set(flags)) != len(flags) or FLAGS <= set(flags):
        raise SystemExit(f"неизвестный или противоречивый флаг {sorted(flags)}: отказ без записи")
    if [x for x in a if x not in flags]:
        raise SystemExit("неизвестный аргумент: отказ без записи")
    if not flags:
        raise SystemExit("нужен --dry-run или --write: отказ без записи")
    return register(dry="--write" not in a, scope=scope)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out), {h: sum(1 for _, x in out if x == h) for h in LD.HS}, "N (без BASE):", LD.n_comparisons(), "code_sha", code_sha()[:12])
