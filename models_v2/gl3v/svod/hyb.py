"""Гибрид в сводке: канал и числа — из блока `hybrid` манифеста `FIX_h<h>.json` (выпуск R8, толкования (114), (118), (120)), не набираются руками и не читаются из таблиц циклов (Р7-W8; прежнее чтение таблиц C2/C4/C7 заменено)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

from .ext import f3
from .frz import FIX_DIR, HS, Ov, f4

REQ = ("id", "stage", "form", "special", "numbers", "frame", "series")  # поля блока `hybrid`, без которых сводка гибрида не строится
NUM = ("m17_dev", "m17_dev_b0", "m17_full", "n_rows_full")


class Hyb(NamedTuple):
    h: int
    id: str  # id канала (T4C8H<h>.F)
    stage: str  # принятая на dev ступень (HH½, P5½, M22)
    form: str  # формула ступени
    special: str  # оговорка статуса ступени (исследовательская, после просмотра / принята по R1)
    m17: float  # М17 full шкалы О, ключи FIX
    dev_f: float  # М17 dev гибрида
    dev_b0: float  # М17 dev базы B0 канала
    keys: int  # число строк full
    file: str  # имя манифеста


def parse(h: int, block: dict | None, name: str, probs: list) -> Hyb | None:
    """Hyb по блоку `hybrid` манифеста; нет блока, поля или числа — причина в `probs`, None."""
    miss = [k for k in REQ if not block or k not in block]
    if miss:
        probs.append(f"{name}: нет блока hybrid с полями {', '.join(miss)} (канал гибрида выпуска R8)")
        return None
    bad = [k for k in NUM if not isinstance(block["numbers"].get(k), (int, float))]
    if bad:
        probs.append(f"{name}: в hybrid.numbers нет чисел {', '.join(bad)}")
        return None
    n = block["numbers"]
    return Hyb(h, block["id"], block["stage"], block["form"], block["special"], float(n["m17_full"]), float(n["m17_dev"]), float(n["m17_dev_b0"]), int(n["n_rows_full"]), name)


def read(root: Path) -> tuple[dict, list, list]:
    """h -> Hyb из блока `hybrid` манифестов FIX; нет манифеста — пусто (сводка по-прежнему собирается). Файлы-входы: манифесты и ряды канала."""
    out, probs, files = {}, [], []
    for h in HS:
        p = root / FIX_DIR / f"FIX_h{h}.json"
        if not p.is_file():
            continue
        try:
            block = json.loads(p.read_text(encoding="utf-8")).get("hybrid")
        except ValueError as e:
            probs.append(f"{p.name}: не разобран ({e})")
            continue
        hb = parse(h, block, p.name, probs)
        if hb is not None:
            out[h] = hb
            files += [p] + [root / f for f in block["series"]]
    return out, probs, files


def overrides(h: int, target, src: dict, probs: list) -> Ov | None:
    hb = src.get("hyb", {}).get(h)
    if hb is None:
        return None
    from .data import M
    nan = float("nan")
    ok = target is not None and hb.m17 <= target
    mark = "" if target is None else " ≤ цели" if ok else " > цели"
    goal = "" if target is None else f"; цель {f3(target)} {'достигнута' if ok else 'не достигнута'} ({(hb.m17 / target - 1) * 100:+.2f} %)".replace(".", ",")
    head = f"{hb.id}: {hb.stage}, канал блока hybrid манифеста FIX, М17 шкалы О на ключах FIX, {hb.keys} строк; {hb.special}"
    gain = f"{(1 - hb.dev_f / hb.dev_b0) * 100:.2f}".replace(".", ",")
    note = f"{head}: М17 full {f4(hb.m17)}; ступень принята на dev (М17 dev F {f4(hb.dev_f)} против B0 {f4(hb.dev_b0)}, {gain} % лучше); {hb.form}{goal} ({hb.file})"
    return Ov(f"FIX:{hb.id}", M(hb.m17, nan, hb.keys, nan, ""), f"{f3(hb.m17)} ({head}){mark}", None, None, "", note)
