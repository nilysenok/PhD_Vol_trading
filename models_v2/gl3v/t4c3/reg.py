"""Р4-T4C3: перечень id цикла 3 и регистрация в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); по 19 пар на h5 и h22 (38), каналы — манифесты `CHANNELS_h5/h22.json`.

  python3 -W ignore -m models_v2.gl3v.t4c3.reg            сухой прогон (печатает пары, ничего не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c3.reg --write    регистрация 38 пар (scope dev); повтор отказан
  python3 -W ignore -m models_v2.gl3v.t4c3.reg full <h> [--write]   пары full принятой цепочки (после dev, до счёта full)

`params_sha` = sha256(sha карточки `C3_CARD.md` + sha манифестов h5 и h22); `code_sha` — файлы пакета (`CODE_FILES`) и `t4c2/rule.py`. Id не начинаются с префиксов цикла 2.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan, hchan

HS = (5, 22)
CARD = chan.ROOT / "docs/otchety/gl3v/T4/C3/C3_CARD.md"
CODE_FILES = ("__init__.py", "frame.py", "steps.py", "chain.py", "ladder.py", "final.py")  # код счёта; reg.py и run.py (ворота, запись) в sha не входят
STEPS = ("B0", "A1", "A1e", "A2", "A2e", "A3a", "A3b", "A4", "A4s", "A5", "A5n", "A6", "A6p", "C1k", "C2k", "F", "F.abl1", "F.abl2", "F.abl3")


def prefix(h: int) -> str:
    return f"T4C3H{h}."


def ids(h: int) -> list:
    return [prefix(h) + s for s in STEPS]


def full_ids(h: int, chain: list) -> list:
    """Пары full: F, к1 и (при принятых ступенях) к2 и абляции; пустая цепочка — F ≡ B0, новых пар нет."""
    if not chain:
        return []
    return [prefix(h) + s + ".full" for s in ("F", "C1k", "C2k")] + [f"{prefix(h)}F.abl{k}.full" for k in range(1, min(len(chain), 3) + 1)]


def code_sha() -> str:
    d = Path(__file__).parent
    h = hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode())
    h.update((d.parent / "t4c2" / "rule.py").read_bytes())
    return h.hexdigest()


def params_sha() -> str:
    mans = [chan.manifest_path(5), hchan.manifest_path(22)]
    if not CARD.exists() or not all(m.exists() for m in mans):
        raise chan.NotFrozen("нет карточки C3 или манифеста каналов: регистрация невозможна")
    return hashlib.sha256((chan.sha_file(CARD) + "".join(chan.sha_file(m) for m in mans)).encode()).hexdigest()


def _pairs(pairs: list, scope: str, note: str, path: Path, dry: bool) -> list:
    chan.load_manifest(5)
    hchan.load_manifest(22)
    sp, sc = params_sha(), code_sha()
    if not dry:
        done = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
        if any((i, str(h)) in done for i, h in pairs):
            raise reestr.RegistryError("часть пар цикла 3 уже зарегистрирована: регистрация не повторяется")
        for i, h in pairs:
            reestr.register(i, "T4", "C3", scope, sc, sp, note, path, h=h)
    return pairs


def register(path: Path = reestr.REESTR, dry: bool = True) -> list:
    return _pairs([(i, h) for h in HS for i in ids(h)], "dev", "гибрид цикл 3 (шкала О), dev", path, dry)


def register_full(h: int, chain: list, path: Path = reestr.REESTR, dry: bool = True) -> list:
    return _pairs([(i, h) for i in full_ids(h, chain)], "full", f"гибрид цикл 3 h{h}, full 2017–2025", path, dry)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["full"]:
        import pickle
        with open(chan.ROOT / f"data/regen/gl3v/T4/T4C3H{a[1]}.unit_h{a[1]}_O.pkl", "rb") as f:
            u = pickle.load(f)
        out = register_full(int(a[1]), u["chain"], dry="--write" not in a)
    else:
        out = register(dry="--write" not in a)
    for i, h in out:
        print(i, h)
    print("пар:", len(out))
