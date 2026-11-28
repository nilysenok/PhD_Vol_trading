"""Р4-H1: регистрация full h1 гибрида ДО счёта (4 пары (id, h1), scope full).

  python3 -W ignore -m models_v2.gl3v.t4c2.fullreg           сухой прогон (ничего не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c2.fullreg --write   регистрация; повтор отказан

`params_sha` = sha256(sha `C2H1_FULL_SPEC.md` + sha `CHANNELS_h1.json`); `code_sha` — файлы листа. Отказ до записи, если нет спецификации или манифест не сходится с файлами.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan, hchan

H = 1
PREFIX = "T4C2H1."
IDS = [PREFIX + s + ".full" for s in ("F", "D1r", "C1k", "C2k")]
SPEC = chan.C2_DOC / "C2H1_FULL_SPEC.md"
CODE = ("m10full.py", "fullframe.py", "fullreg.py", "fullrun.py")


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE).encode())
    h.update((d.parent / "t4" / "c1_m10.py").read_bytes())
    return h.hexdigest()


def params_sha() -> str:
    if not SPEC.exists():
        raise chan.NotFrozen("нет C2H1_FULL_SPEC.md: регистрация невозможна")
    return hashlib.sha256((chan.sha_file(SPEC) + chan.sha_file(hchan.manifest_path(H))).encode()).hexdigest()


def registered(path: Path = reestr.REESTR) -> set:
    return {r["id"] for r in reestr.read(path) if r["kind"] == "reg" and r.get("h") == str(H)}


def register(path: Path = reestr.REESTR, dry: bool = True) -> list:
    hchan.load_manifest(H)
    sp, sc = params_sha(), code_sha()
    if not dry:
        done = registered(path) & set(IDS)
        if done:
            raise reestr.RegistryError(f"часть пар full h1 уже зарегистрирована: {sorted(done)}")
        for i in IDS:
            reestr.register(i, "T4", "C2", "full", sc, sp, "гибрид цикл 2 h1, full 2017–2025 (Р4-H1, Ж-314 п. 5)", path, h=H)
    return [(i, H) for i in IDS]


if __name__ == "__main__":
    for i, h in register(dry="--write" not in sys.argv[1:]):
        print(i, h)
