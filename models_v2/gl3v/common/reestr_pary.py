"""Строки реестра по множеству пар (id, h): общий отбор для регистраций кругов (`harj_k3`, `harj_k4`, `harj_k5`).
Отбор по префиксу id (`K5.`) ловит чужие строки с тем же префиксом (например `K5.k1-N-W6.T2019` пакета ITOG); единица реестра — пара (id, h), по ней и отбираем."""
from __future__ import annotations

from collections.abc import Iterable


def rows_of_pairs(rows: Iterable[dict], pairs: Iterable[tuple], kind: str | None = None) -> list:
    """Строки `rows` (как их даёт `reestr.read`), у которых (id, h) входит в `pairs`; `kind` — 'reg' | 'res' или None (обе). h сравнивается как строка числа ('1', '5', '22')."""
    keys = {(str(i), str(int(h))) for i, h in pairs}
    return [r for r in rows if (r["id"], str(r.get("h", ""))) in keys and (kind is None or r["kind"] == kind)]
