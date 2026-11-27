"""Цикл 2 гибрида, h5: перечень id карточки `T4/C2/C2_CARD.md` и регистрация в реестре ДО счёта (`common/reestr.py`).

Регистрация возможна только при манифесте заморозки каналов (`chan.load_manifest`): `params_sha` = sha256(sha карточки + sha манифеста).
По умолчанию — сухой прогон: ничего не пишет, печатает пары. Запись — только `register(..., dry=False)` и только при совпадении перечня с карточкой.
Единица N — пара (id, h); 25 пар на h5. Счёта здесь нет.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan

CARD = chan.C2_DOC / "C2_CARD.md"
# код счёта; reg.py (перечень id) в sha не входит; ступени цикла 1 (`t4/c1_*`) заморожены, их sha — в замыкании `c1_run`
CODE_FILES = ("__init__.py", "chan.py", "blend.py", "frame2.py", "rstage.py", "rule.py", "chain.py", "ladder.py", "final.py", "run.py")
H = 5
# порядок п. 9 блока: смешивание → доверие → робастные поправки → внутридневные → нормировка → диапазонная → режимная → комбинация → контроли
STEPS = ("B0", "P1", "P1e", "X1", "X1n", "R1", "R2", "R1s", "W1", "W1s", "W1p", "N1", "N1n", "D1", "D1r", "G1",
         "F", "F.abl1", "F.abl2", "F.abl3", "F.abl4", "F.abl5", "F.abl6", "C1k", "C2k")
PREFIX = "T4C2."


def ids() -> list:
    return [PREFIX + s for s in STEPS]


def code_sha() -> str:
    d = Path(__file__).parent
    return hashlib.sha256("".join(f"{n}:{(d / n).read_bytes().hex()}" for n in CODE_FILES).encode()).hexdigest()


def params_sha(manifest: Path | None = None) -> str:
    """sha256(sha карточки + sha манифеста каналов): регистрация привязана к тексту карточки и к составу каналов."""
    m = Path(manifest or chan.manifest_path(H))
    if not CARD.exists() or not m.exists():
        raise chan.NotFrozen("нет карточки или манифеста каналов: регистрация невозможна")
    return hashlib.sha256((chan.sha_file(CARD) + chan.sha_file(m)).encode()).hexdigest()


def register(manifest: Path | None = None, path: Path = reestr.REESTR, dry: bool = True) -> list:
    """Регистрирует все пары (id, h5) scope dev; dry — только вернуть пары. Дубль пары — `RegistryError` (реестр только дополняется)."""
    chan.load_manifest(H, manifest)  # отказ NotFrozen до любой записи
    sha_p, sha_c = params_sha(manifest), code_sha()
    pairs = [(i, H) for i in ids()]
    if not dry:
        done = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
        if any((i, str(H)) in done for i, _ in pairs):
            raise reestr.RegistryError("часть пар цикла 2 уже зарегистрирована: регистрация не повторяется")
        for i, h in pairs:
            reestr.register(i, "T4", "C2", "dev", sha_c, sha_p, "гибрид цикл 2 h5", path, h=h)
    return pairs


if __name__ == "__main__":
    for i, h in register(dry=True):
        print(i, h)
