"""(142), (144): числа строк «HAR-J (простая)» на слайде 7 сверяются с рядом версии роли simple манифеста независимо от пути построения слайда (№ 182 в, 225 а).

Источники оракула: график — `TAB/T2019/T2019.csv` (строка рекомендованной версии, тест 2019); таблица М17 full и таблица статуса — независимый счёт `tab3.simple` по снимку манифестов.
"""
from __future__ import annotations

import json

from ..tab3 import simple as T
from .cell import SNAP
from .src import GL, Src

T2019 = f"{GL}/TAB/T2019/T2019.csv"
SIMPLE_H = (1, 5)


def _f4(x) -> str:
    return f"{float(x):.4f}".replace(".", ",")


def _cells(ln: str) -> list[str]:
    return [c.strip() for c in ln.strip().strip("|").split("|")]


def problems7(text: str, src: Src, name: str) -> list[str]:
    """Числа простой на слайде 7: график (итог h1, h5), таблица М17 full (итог), таблица статуса (текущая М17 и версия)."""
    snap = json.loads(src.text(SNAP))
    orc = T.oracle(snap)
    t19 = {int(r["h"]): r for r in src.rows(T2019) if r["model"] == "HAR-J" and r["tag"] == "rec"}
    bad = []
    for ln in text.splitlines():
        c = _cells(ln) if ln.startswith("|") else []
        if not c or name not in c[0]:
            continue
        if c[0] == name:  # график: «было / итог» по трём горизонтам
            bad += [f"график h{h}: {c[2 * i + 2]} ≠ {_f4(t19[h]['qlike_m17'])} (T2019, рекомендованная)" for i, h in enumerate(SIMPLE_H) if c[2 * i + 2] != _f4(t19[h]["qlike_m17"])]
        elif c[0].startswith(f"{name} h"):
            h = int(c[0][len(name) + 2:])
            v = T.version(snap, h)
            if len(c) == 6:  # таблица 3.6: итог на общих ключах
                want = _f4(orc[h]["qlike_m17"])
                bad += [f"таблица М17 h{h}: {c[3]} ≠ {want}"] if c[3] != want else []
            else:  # таблица статуса: текущая М17 full и версия текущей
                want = [_f4(v["m17_full_cal"]), f"`{v['series_id']}, {v['kl'].replace('KL', 'КЛ')}`"]
                bad += [f"статус h{h}: {c[1:3]} ≠ {want}"] if c[1:3] != want else []
    return bad
