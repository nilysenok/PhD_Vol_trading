"""Р9-T12b: манифесты закрытого выпуска FIX R11 — живые (пока он текущий) или архивные `FIX/arhiv/FIX_h<h>_<rev8>.json` (после заморозки R12).

Тест закрытого выпуска читает манифест своего выпуска, а не «текущий код = 11» (классы № 178/215, № 224 г). Только чтение."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "docs/otchety/gl3v/FIX"
HS = (1, 5, 22)


def find_release(h: int, release: int, live: Path = FIX, arch: Path | None = None) -> Path:
    """Путь манифеста горизонта h с `release`: сначала живой, затем архив (имя архива — первые 8 знаков коммита следующего выпуска, поэтому ищем по номеру выпуска)."""
    arch = Path(arch) if arch is not None else Path(live) / "arhiv"
    cands = [Path(live) / f"FIX_h{h}.json", *sorted(arch.glob(f"FIX_h{h}_*.json"))]
    for p in cands:
        if p.exists() and json.loads(p.read_text(encoding="utf-8")).get("release") == release:
            return p
    raise FileNotFoundError(f"манифест FIX h{h} выпуска R{release} не найден ни среди живых, ни в архиве")


def load_release(h: int, release: int, live: Path = FIX, arch: Path | None = None) -> dict:
    return json.loads(find_release(h, release, live, arch).read_text(encoding="utf-8"))


def copy_release(release: int, out: Path, live: Path = FIX, arch: Path | None = None) -> Path:
    """Копия манифестов выпуска как `FIX_h<h>.json` в каталоге `out` — вход `fix_h.check(h, out)`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for h in HS:
        shutil.copyfile(find_release(h, release, live, arch), out / f"FIX_h{h}.json")
    return out
