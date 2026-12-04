"""Строки сравнения по сложности с общей моделью: значения общей модели — из `TABL_2_8_PROEKT.csv` как есть (не пересчитываются)."""
from __future__ import annotations

import csv
from pathlib import Path

from .tabl_fmt import num, span

SHOW = ("max_depth", "n_estimators", "число входов", "число деревьев (факт по якорям)", "зёрна")
VER_COL, VAL_COL, PAR_COL = "итоговая версия", "итоговая: значение", "параметр"


def general(path: Path) -> dict:
    """{(параметр, h): (версия, значение)} по показателям SHOW; нет строки — ValueError."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {(r[PAR_COL], int(r["h"])): (r[VER_COL], r[VAL_COL]) for r in rows if r[PAR_COL] in SHOW}
    return out


def mine(name: str, gp: dict, fx: dict, h: int) -> str:
    """Значение показателя у версии по тикерам, горизонт h."""
    if name in gp["params"]:
        s = gp["params"][name][h]
        return f"{span(s['min'], s['max'])}; чаще всего {num(s['mode'])}"
    if name == "число входов":
        return fx["inputs"][1]
    if name == "зёрна":
        return f"{len(fx['seeds'])} ({', '.join(str(x) for x in fx['seeds'])})"
    return f"{fx['trees'][h]:.1f} по {fx['n_models'][h]} моделям (= n_estimators); листьев: не сохранено"


def rows(path: Path, gp: dict, fx: dict, horizons) -> list:
    """[{показатель, h, версия общей, общая, по тикерам}] — сравнение по сложности."""
    g = general(path)
    out = []
    for name in SHOW:
        for h in horizons:
            if (name, h) not in g:
                raise ValueError(f"в {path.name} нет строки «{name}» для h{h}")
            ver, val = g[(name, h)]
            out.append({"показатель": name, "h": h, "версия общей модели": ver, "общая модель": val, "по тикерам": mine(name, gp, fx, h)})
    return out
