"""Р7-K11V, K11V1-2 и Г-пары Б, В2: регистрация пар цикла C11 в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h): В1 — 12 пар dev `T4C11V1H22.*` (h22), Б — `T4C11B.G` (h5), В2 — `T4C11V2H22.G` (h22); всего 14.

  python3 -W ignore -m models_v2.gl3v.t4c11v.reg11 --dry-run   печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4c11v.reg11 --write     регистрация 14 пар; все отказы — до первой записи

Отказ до записи: пара не заявлена в `ladder11`; дубли; любая пара уже зарегистрирована; в реестре уже есть результаты `T4C11V1H22*`, `T4C11B*`, `T4C11V2H22*` (регистрация после счёта, № 174); sha входов не сошлись с PIN
(`kadr11.PIN`); нет карточек, ARH или скриптов (Г-пар включительно); нет выходов `diag/out` В2; неизвестный флаг. S1 и S2 регистрируются при ожидаемом отказе (решение (125)).
`code_sha` — замыкание импортов расчётных модулей t4c11v внутри `models_v2/gl3v` (№ 217; слои ввода-вывода `reg11`, `run11`, `io11`, `rep11`, `full11`, `repf11`, `lens`, `repg11` в замыкание не входят);
`params_sha` — по группе: В1 = sha256(карточка и ARH11_V1, скрипты `V1/diag`, PIN входов); Б = карточка, ARH11_B и скрипты `B/diag`; В2 = карточка, ARH11_V2, скрипты и выходы `V2/diag`. Группы независимы:
правка входов одной группы не ломает сторож другой. N В1 — по своим строкам `T4C11V1*` (`n_own`, № 178, 215); N Холма В1 — пары без B0 и G (10); у Б и В2 ступеней нет."""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c11v import kadr11 as K, ladder11 as LD

PKG = Path(__file__).parent
ROOT = reestr.ROOT
DOC = ROOT / LD.DOC
CALC = ("kadr11", "form11", "ladder11", "perm11", "calc11")
FLAGS = {"--write", "--dry-run"}
PREFIXES = ("T4C11V1H22.", "T4C11B.", "T4C11V2H22.")
GROUPS = ("V1", "B", "V2")
TEAM, CYCLE = "T4", "C11"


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
    """Замыкание импортов внутри `models_v2/gl3v` от расчётных модулей t4c11v (файлы, по возрастанию пути)."""
    todo = [f"models_v2.gl3v.t4c11v.{m}" for m in entries]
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
        raise Refusal(f"входы C11 не сходятся с PIN: регистрация невозможна ({e})") from e


def inputs_of(group: str) -> list:
    if group == "V1":
        return [DOC / "V1/C11_CARD_h22_V1.md", DOC / "V1/ARH11_V1.md"] + [ROOT / p for p in sorted(LD.g_paths() + [f"{LD.DIAG_V1}/{s}" for s in LD.COMMON_SCRIPTS])]
    g = LD.G_B if group == "B" else LD.G_V2
    card = "C11_CARD_h5.md" if group == "B" else "C11_CARD_h22_V2.md"
    arh = "ARH11_B.md" if group == "B" else "ARH11_V2.md"
    sub = Path(g["doc"]).name
    fl = [DOC / sub / card, DOC / sub / arh] + [DOC / sub / "diag" / s for s in sorted(g["scripts"])]
    if group == "V2":
        fl += sorted((DOC / sub / "diag/out").glob("*"))
    return fl


def params_sha(group: str) -> str:
    fl = inputs_of(group)
    miss = [p.name for p in fl if not p.exists()]
    if miss or (group == "V2" and not any(p.parent.name == "out" for p in fl)):
        raise Refusal(f"нет карточки, ARH, скрипта или выхода группы {group}: регистрация невозможна ({miss[:3]})")
    m = hashlib.sha256()
    for p in fl:
        m.update(f"{p.relative_to(ROOT)}:{hashlib.sha256(p.read_bytes()).hexdigest()}".encode())
    if group == "V1":
        for name in sorted(K.PIN):
            m.update(f"{name}:{K.PIN[name]}".encode())
    return m.hexdigest()


def group_of(rid: str) -> str:
    return "V1" if rid.startswith(PREFIXES[0]) else ("B" if rid.startswith(PREFIXES[1]) else "V2")


def note_of(rid: str) -> str:
    if rid == LD.G_B["id"]:
        return LD.g_note(LD.G_B)
    if rid == LD.G_V2["id"]:
        return LD.g_note(LD.G_V2)
    return LD.note_of(LD.base_id(rid))


def own_pairs(path: Path = reestr.REESTR, scope: str = "dev", prefix: str = PREFIXES[0]) -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(prefix) and r["scope"] == scope}


def n_own(path: Path = reestr.REESTR, prefix: str = PREFIXES[0]) -> int:
    """Число пар `prefix*` (dev и full) — по своим строкам, не по живому концу реестра."""
    return len({(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(prefix)})


def n_holm(path: Path = reestr.REESTR) -> int:
    """N Холма В1: пары dev `T4C11V1H22.*` без B0 и G (10)."""
    return len({r["id"] for r in reestr.read(path) if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith(PREFIXES[0]) and r["id"][len(PREFIXES[0]):] not in LD.NOT_HYP})


def _check(pairs: list, path: Path) -> None:
    declared = {(a, str(b)) for a, b in LD.all_pairs()}
    bad = [(i, h) for i, h in pairs if (i, str(h)) not in declared]
    if bad:
        raise Refusal(f"не заявлено в `ladder11`: {bad[:3]}")
    if len(set(pairs)) != len(pairs):
        raise Refusal("дубли пар в списке регистрации")
    if any(r["kind"] == "res" and r["id"].startswith(PREFIXES) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4C11V1H22*, T4C11B* или T4C11V2H22*: регистрация после счёта не допускается")
    done = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("часть пар цикла C11 уже зарегистрирована: регистрация не повторяется")


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None) -> list:
    pairs = LD.all_pairs() if pairs is None else list(pairs)
    _check(pairs, path)
    pin_check()
    sc = code_sha()
    sp = {g: params_sha(g) for g in GROUPS}                                       # все отказы — до первой записи
    if dry:
        return pairs
    for i, h in pairs:
        reestr.register(i, TEAM, CYCLE, "dev", sc, sp[group_of(i)], note_of(i), path, h=h)
    return pairs


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-") and x != "-"]
    if set(flags) - FLAGS or len(set(flags)) != len(flags) or FLAGS <= set(flags):
        raise SystemExit(f"неизвестный или противоречивый флаг {sorted(flags)}: отказ без записи")
    pos = [x for x in a if x not in flags]
    if pos:
        raise SystemExit(f"неизвестный аргумент {pos} (full — `full11`): отказ без записи")
    if not flags:
        raise SystemExit("нужен --dry-run или --write: отказ без записи")
    return register(dry="--write" not in a)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out), {g: sum(1 for i, _ in out if group_of(i) == g) for g in GROUPS}, "code_sha", code_sha()[:12], "params_sha", {g: params_sha(g)[:12] for g in GROUPS})
