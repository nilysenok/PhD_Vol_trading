"""Пометки «воспроизведение» сводки (Р4-COV, решение владельца 28.11: «Исправить обозначение «совпало» в последней сводке.»).

LSTM и GRU: исходный запуск не найден, ряды — 3910 строк вместо 4284 (`M7/NN_CLOSE.md`), поэтому «совпало с печатью» не пишется.
LightGBM h=5: печатное число не воспроизводится, причина не установлена (`T3/C6/C6_DEV.md`, раздел «Расхождение LightGBM h5»).
"""

from __future__ import annotations

import re
from pathlib import Path

NN_FILE = "docs/otchety/gl3v/M7/NN_CLOSE.md"
ROW = re.compile(r"^\|\s*\d+\s*\|\s*(LSTM|GRU)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", re.M)


def read_nn(root: Path) -> tuple[dict, list, list]:
    """модель -> (строк в эталонном окне, строк в ряду сетей); нет файла или строк — отказ."""
    p = Path(root) / NN_FILE
    if not p.is_file():
        return {}, [f"нет файла {NN_FILE}"], []
    out: dict = {}
    for m, a, b in ROW.findall(p.read_text(encoding="utf-8")):
        if m in out and out[m] != (int(a), int(b)):
            return {}, [f"{NN_FILE}: у {m} разные числа строк по горизонтам"], [p]
        out[m] = (int(a), int(b))
    miss = [m for m in ("LSTM", "GRU") if m not in out]
    return out, [f"{NN_FILE}: нет строки {m}" for m in miss], [p]


def _f(x) -> str:
    return "—" if x is None or x != x else f"{x:.3f}".replace(".", ",")


def note(m: str, h: int, ok, diss: float, rep, nn: dict | None) -> str:
    """Пометка к «Воспроизведению»; пусто — прежний вывод (совпало / не совпало с печатью)."""
    fmt = _f
    if nn is not None and m in ("LSTM", "GRU") and m in nn:
        a, b = nn[m]
        return f"не воспроизведено: исходный запуск не найден, {b} строк вместо {a}"
    if (m, h) == ("LightGBM", 5) and ok is False:
        return f"не совпало с печатью: А1; {fmt(diss)} не воспроизводится ({fmt(rep)}), причина не установлена"
    return ""
