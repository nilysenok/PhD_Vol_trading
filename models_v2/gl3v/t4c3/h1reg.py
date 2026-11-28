"""Р4-T4C3, часть 1: регистрация гибрида h1 на шкале О ДО счёта (4 пары (id, h1), scope full).

  python3 -W ignore -m models_v2.gl3v.t4c3.h1reg           сухой прогон (ничего не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c3.h1reg --write   регистрация; повтор отказан

`params_sha` = sha256(sha `C2H1_FULL_O_SPEC.md` + sha `CHANNELS_h1.json`); `code_sha` — файлы листа. Id не пересекаются с `T4C2H1.*` (закрытые отчёты считают N по своему перечню).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan, hchan

H = 1
PREFIX = "T4C3H1."
IDS = [PREFIX + s + ".full" for s in ("F", "D1r", "C1k", "C2k")]
SPEC = chan.C2_DOC / "C2H1_FULL_O_SPEC.md"
CODE = ("frame.py", "h1.py")


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE).encode())
    h.update((d.parent / "t4" / "c1_m10.py").read_bytes())
    return h.hexdigest()


def params_sha() -> str:
    if not SPEC.exists():
        raise chan.NotFrozen("нет C2H1_FULL_O_SPEC.md: регистрация невозможна")
    return hashlib.sha256((chan.sha_file(SPEC) + chan.sha_file(hchan.manifest_path(H))).encode()).hexdigest()


def registered(path: Path = reestr.REESTR) -> set:
    return {r["id"] for r in reestr.read(path) if r["kind"] == "reg" and r.get("h") == str(H)}


def gate(path: Path = reestr.REESTR) -> None:
    """Старт счёта: манифест сходится, 4 пары зарегистрированы, спецификация и код те же, что при регистрации."""
    hchan.load_manifest(H)
    rows = {r["id"]: r for r in reestr.read(path) if r["kind"] == "reg" and r.get("h") == str(H)}
    miss = [i for i in IDS if i not in rows]
    if miss:
        raise chan.NotFrozen(f"не зарегистрировано до расчёта: {miss}")
    if any(rows[i]["params_sha"] != params_sha() or rows[i]["code_sha"] != code_sha() for i in IDS):
        raise chan.NotFrozen("спецификация, манифест или код изменены после регистрации")


def register(path: Path = reestr.REESTR, dry: bool = True) -> list:
    hchan.load_manifest(H)
    sp, sc = params_sha(), code_sha()
    if not dry:
        done = registered(path) & set(IDS)
        if done:
            raise reestr.RegistryError(f"часть пар h1 шкалы О уже зарегистрирована: {sorted(done)}")
        for i in IDS:
            reestr.register(i, "T4", "C3", "full", sc, sp, "гибрид h1 на шкале О, full 2017–2025 (Р4-T4C3, толкование (48))", path, h=H)
    return [(i, H) for i in IDS]


if __name__ == "__main__":
    for i, h in register(dry="--write" not in sys.argv[1:]):
        print(i, h)
