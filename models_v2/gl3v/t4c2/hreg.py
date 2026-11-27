"""Цикл 2 гибрида, h = 1 и 22: манифест каналов, перечень id и регистрация в реестре ДО счёта (код h5 — `reg.py`, не меняется).

  python3 -W ignore -m models_v2.gl3v.t4c2.hreg manifest <h>   пишет `CHANNELS_h<h>.json` (только если файла нет)
  python3 -W ignore -m models_v2.gl3v.t4c2.hreg <h>            сухой прогон регистрации (ничего не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c2.hreg <h> --write    регистрация 25 пар (id, h<h>); повтор отказан

Единица N — пара (id, h); id — `T4C2H<h>.<ступень>`, перечень ступеней — как у h5 (`reg.STEPS`). `params_sha` = sha256(sha карточки + sha манифеста).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan, hchan, reg

CODE_FILES = reg.CODE_FILES + ("hchan.py", "hrun.py")


def card_path(h: int) -> Path:
    return chan.C2_DOC / f"C2H{h}_CARD.md"


def prefix(h: int) -> str:
    return f"T4C2H{h}."


def ids(h: int) -> list:
    return [prefix(h) + s for s in reg.STEPS]


def code_sha() -> str:
    d = Path(__file__).parent
    return hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode()).hexdigest()


def write_manifest(h: int) -> Path:
    p = hchan.manifest_path(h)
    if p.exists():
        raise FileExistsError(f"{p.name} уже есть: перезапись отказана")
    p.write_text(json.dumps(hchan.build_manifest(h), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return p


def params_sha(h: int) -> str:
    if not card_path(h).exists() or not hchan.manifest_path(h).exists():
        raise chan.NotFrozen("нет карточки или манифеста каналов: регистрация невозможна")
    return hashlib.sha256((chan.sha_file(card_path(h)) + chan.sha_file(hchan.manifest_path(h))).encode()).hexdigest()


def register(h: int, path: Path = reestr.REESTR, dry: bool = True) -> list:
    """Регистрирует все пары (id, h) scope dev; dry — только вернуть пары. Отказ NotFrozen до любой записи; дубль — `RegistryError`."""
    if h not in hchan.HS:
        raise ValueError(f"h = {h}: цикл 2 этого листа — h1 и h22")
    hchan.load_manifest(h)
    sha_p, sha_c = params_sha(h), code_sha()
    pairs = [(i, h) for i in ids(h)]
    if not dry:
        done = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
        if any((i, str(h)) in done for i, _ in pairs):
            raise reestr.RegistryError(f"часть пар цикла 2 h{h} уже зарегистрирована: регистрация не повторяется")
        for i, hh in pairs:
            reestr.register(i, "T4", "C2", "dev", sha_c, sha_p, f"гибрид цикл 2 h{h}", path, h=hh)
    return pairs


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["manifest"]:
        print("записан", write_manifest(int(a[1])).name)
    else:
        for i, hh in register(int(a[0]), dry="--write" not in a):
            print(i, hh)
