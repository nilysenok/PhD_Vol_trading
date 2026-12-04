"""HARJ H5: строки таблицы ступеней из кадров (записанных рядов) и допуск из MANIFEST. Единственный путь от рядов к числам выходов: `run` и `--check` строят строки одной функцией."""
from __future__ import annotations

from . import crit, metrics, spec as S


def rows_from(lad, adm: dict) -> list:
    """Строка на каждую ступень лестницы: допуск (из `adm`: {n: {admitted, why}}), М17 dev / full и доля замен из кадров `lad` (full — только у посчитанных)."""
    out = []
    for st in S.LADDER:
        a = adm[st.n]
        dev = lad.final(st, "dev") if lad.has(st, "dev") else None
        full = lad.final(st, "full") if lad.has(st, "full") else None
        out.append({"n": st.n, "st": st, "id": st.rid, "name": st.name, "admitted": bool(a["admitted"]), "why": list(a["why"]),
                    "m17_dev": metrics.m17_of(dev, "dev") if dev is not None else None, "m17_full": metrics.m17_of(full, "full") if full is not None else None,
                    "repl_dev": metrics.repl_share(dev) if dev is not None else None, "repl_full": metrics.repl_share(full) if full is not None else None})
    return out


def chosen_from(rows: list) -> str | None:
    """Выбор по числам рядов: первая снизу допущенная ступень с М17 full ≤ цели (те же функции, что в `walk`)."""
    order = [r["n"] for r in rows]
    return crit.select_first(order, {r["n"]: r["admitted"] for r in rows}, {r["n"]: r["m17_full"] for r in rows})


def role(st: S.Step, sel: str | None, admitted: bool) -> str:
    """Роль full ступени: ниже выбранной — ворота (не прошла), выбранная — ворота (прошла), выше — справочно, после записи выбора."""
    order = [s.n for s in S.LADDER]
    i, j = order.index(st.n), len(order) if sel is None else order.index(sel)
    if i < j:
        return "ворота: не прошла" if admitted else "не допущена"
    return "ворота: прошла (ВЫБОР)" if i == j else "справочно, после записи выбора"
