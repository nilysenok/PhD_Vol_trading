"""Р4-T4C4a: перечень id цикла 4 и регистрация в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h): 17 пар на h5 и h22, 18 на h1 (с `BD`) — 52 пары; плюс 4 пары h1 на ключах FIX.

  python3 -W ignore -m models_v2.gl3v.t4c4.reg              сухой прогон (печатает пары, ничего не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c4.reg --write      регистрация 52 пар (scope dev); повтор отказан
  python3 -W ignore -m models_v2.gl3v.t4c4.reg k [--write]  4 пары `T4C4K.*.full` (гибрид h1 на ключах FIX, h = 1)
  python3 -W ignore -m models_v2.gl3v.t4c4.reg full <h> [--write]   пары full принятой цепочки (после dev, до счёта full)

`params_sha` = sha256(sha карточки `C4_CARD.md` + sha файлов каналов цикла 4 и манифестов + sha `FIX_h*.json`); `code_sha` — файлы пакета (`CODE_FILES`), `t4c2/rule.py`, `t4c3/h1.py`.
Для пар `T4C4K` — свой `code_sha` (`K_CODE_FILES`, `t4/c1_m10.py`). Id не начинаются с префиксов циклов 1–3.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c4 import fixarch as CH

HS = (1, 5, 22)
CARD = C2.ROOT / "docs/otchety/gl3v/T4/C4/C4_CARD.md"
PKG = Path(__file__).parent
CODE_FILES = ("__init__.py", "chan.py", "frame.py", "steps.py", "chain.py", "ladder.py", "final.py", "l4.py")  # код счёта; reg.py и run.py (ворота, запись) в sha не входят
EXTRA = (PKG.parent / "t4c2" / "rule.py", PKG.parent / "t4c3" / "h1.py", PKG.parent / "t4c3" / "frame.py", PKG.parent / "t4" / "c1_m10.py")
K_CODE_FILES = ("__init__.py", "chan.py", "frame.py", "h1k.py")
K_EXTRA = (PKG.parent / "t4c3" / "h1.py", PKG.parent / "t4" / "c1_m10.py")
STEPS = ("B0", "E1", "E2", "E3", "E3s", "E4", "E4p", "E5", "E5p", "E6", "E6p", "C1k", "C2k", "F", "F.abl1", "F.abl2", "F.abl3")
K_PREFIX, K_STEPS = "T4C4K.", ("F", "D1r", "C1k", "C2k")


def prefix(h: int) -> str:
    return f"T4C4H{h}."


def ids(h: int) -> list:
    """17 id горизонта; на h1 добавлен `BD` (D1 над B0 в кадре цикла 4 — база слота)."""
    return [prefix(h) + s for s in (("BD",) if h == 1 else ()) + STEPS]


def k_ids() -> list:
    return [K_PREFIX + s + ".full" for s in K_STEPS]


def full_ids(h: int, chain: list) -> list:
    """Пары full: F, к1 и (при принятых ступенях) к2 и абляции; пустая цепочка — F ≡ B0, новых пар нет."""
    if not chain:
        return []
    return [prefix(h) + s + ".full" for s in ("F", "C1k", "C2k")] + [f"{prefix(h)}F.abl{k}.full" for k in range(1, min(len(chain), 3) + 1)]


def _sha(files: tuple, extra: tuple) -> str:
    h = hashlib.sha256("".join(f"{n}:{(PKG / n).read_bytes().hex()}" for n in files).encode())
    for p in extra:
        h.update(p.read_bytes())
    return h.hexdigest()


def code_sha() -> str:
    return _sha(CODE_FILES, EXTRA)


def k_code_sha() -> str:
    return _sha(K_CODE_FILES, K_EXTRA)


def inputs_of(hs: tuple = HS) -> list:
    """Файлы входов: карточка, каналы цикла 4 (свои файлы, манифесты), FIX."""
    files = [CARD] + [CH.fix_path(h) for h in hs]
    for h in hs:
        files += CH.channel_files(h)
    return sorted(set(files), key=CH.sort_key)


def params_sha(hs: tuple = HS) -> str:
    fl = inputs_of(hs)
    if not all(p.exists() for p in fl):
        raise C2.NotFrozen(f"нет карточки C4, FIX или файла канала: регистрация невозможна ({[p.name for p in fl if not p.exists()][:3]})")
    return hashlib.sha256("".join(f"{p.name}:{C2.sha_file(p)}" for p in fl).encode()).hexdigest()


def _pairs(pairs: list, scope: str, note: str, path: Path, dry: bool, sp: str, sc: str) -> list:
    if not dry:
        done = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
        if any((i, str(h)) in done for i, h in pairs):
            raise reestr.RegistryError("часть пар цикла 4 уже зарегистрирована: регистрация не повторяется")
        for i, h in pairs:
            reestr.register(i, "T4", "C4", scope, sc, sp, note, path, h=h)
    return pairs


def register(path: Path = reestr.REESTR, dry: bool = True) -> list:
    for h in HS:
        CH.check_versions(h)
        CH.check_manifest_ids(h)
    return _pairs([(i, h) for h in HS for i in ids(h)], "dev", "гибрид цикл 4 (шкала О), dev", path, dry, params_sha(), code_sha())


def register_k(path: Path = reestr.REESTR, dry: bool = True) -> list:
    CH.check_versions(1)
    return _pairs([(i, 1) for i in k_ids()], "full", "гибрид h1 на ключах FIX, full 2017–2025 (Р4-T4C4a, толкование (60))", path, dry, params_sha((1,)), k_code_sha())


def register_full(h: int, chain: list, path: Path = reestr.REESTR, dry: bool = True) -> list:
    return _pairs([(i, h) for i in full_ids(h, chain)], "full", f"гибрид цикл 4 h{h}, full 2017–2025", path, dry, params_sha(), code_sha())


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["full"]:
        import pickle

        from models_v2.gl3v.t4c4 import run
        with open(run.unit_path(int(a[1])), "rb") as f:
            u = pickle.load(f)
        out = register_full(int(a[1]), u["chain"], dry="--write" not in a)
    elif a[:1] == ["k"]:
        out = register_k(dry="--write" not in a)
    else:
        out = register(dry="--write" not in a)
    for i, h in out:
        print(i, h)
    print("пар:", len(out))
