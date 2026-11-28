"""Резерв гибрида h = 5, 22 — F последнего цикла (толкование (67)): F ≡ B0, B0 — канал с минимальным М17 dev (`T4/C4/C4_CARD.md`, столбец «B0 по FIX dev»).

Источник — карточка цикла 4, а не константа: строка горизонта даёт букву B0 (H / X / L) и канал в этом столбце (id ряда, КЛ по тексту ячейки).
"""
from __future__ import annotations

import re

from ..common.data import ROOT
from . import series as S

CARD = ROOT / "docs/otchety/gl3v/T4/C4/C4_CARD.md"
COLUMN = {"H": 1, "X": 2, "L": 3}  # номер ячейки строки таблицы (после номера h)


def card_row(h: int) -> list:
    """Ячейки строки горизонта таблицы B0 карточки цикла 4; нет строки — NoSeries."""
    for line in CARD.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0] == str(h):
            return cells
    raise S.NoSeries(f"{CARD.name}: нет строки h = {h} таблицы B0")


def kl_of(cell: str) -> str:
    """КЛ канала по тексту ячейки («+ КЛ1» → KL1); без указания — KL0 (ряд без калибровки)."""
    m = re.search(r"КЛ(\d)", cell)
    return f"KL{m.group(1)}" if m else "KL0"


def reserve(h: int) -> tuple:
    """(id ряда, КЛ, имя модели по FIX): канал B0 цикла 4; метка модели — из версии манифеста FIX (HAR-C, LightGBM)."""
    cells = card_row(h)
    b0 = cells[4]
    if b0 not in COLUMN:
        raise S.NoSeries(f"{CARD.name}: h = {h}, B0 = {b0!r} не H / X / L")
    cell = cells[COLUMN[b0]]
    sid = re.search(r"`([^`]+)`", cell).group(1)
    kl = kl_of(cell)
    return sid, kl, S.find_version(h, sid, kl)["model"]
