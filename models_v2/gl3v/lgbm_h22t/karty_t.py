"""Сверка карточек с регистрацией (`--check-cards`): sha256 файлов карточек и PORYADOK.md = записанным в REGISTR.md; время регистрации (МСК) раньше записи любого ряда листа."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h22t import rjady

CARDS_DIR = rjady.REPO / "docs/plany/lgbm/gipotezy_h22_r7"
IDS = ("H22-40", "H22-41", "H22-42", "PORYADOK")


def reg_time(text: str) -> float:
    """Время регистрации (самое раннее из строк таблицы REGISTR.md), unix-секунды; время в файле — МСК."""
    ts = re.findall(r"\| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) MSK \|", text)
    if not ts:
        raise SystemExit("отказ: в REGISTR.md нет времени регистрации")
    return min(pd.Timestamp(t, tz="Europe/Moscow").timestamp() for t in ts)


def cards_ok(reg: Path = CARDS_DIR / "REGISTR.md", cards: Path = CARDS_DIR, out: Path = rjady.OUT) -> list:
    """Список расхождений (пусто = OK): sha карточек; ряды листа не раньше времени регистрации (mtime − 1 с)."""
    text, bad = Path(reg).read_text(), []
    t0 = reg_time(text)
    for cid in IDS:
        m = re.search(rf"\| {cid} \|[^|]*\| ([0-9a-f]{{64}}) \|", text)
        if m is None or hashlib.sha256((Path(cards) / f"{cid}.md").read_bytes()).hexdigest() != m.group(1):
            bad.append(f"{cid}: изменён или не зарегистрирован")
    for p in (Path(out).glob("*.h22.s*.y*") if Path(out).exists() else []):
        if p.stat().st_mtime - 1.0 < t0:
            bad.append(f"{p.name}: записан раньше регистрации карточек")
    return bad
