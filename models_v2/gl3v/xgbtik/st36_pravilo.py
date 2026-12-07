"""Правило выбора круга 11 (`krug_11/KARTOCHKA_K11.md`, п. 3–5) — чистые функции; допуск и мера — `st30_pravilo` (чтение А, dev).

Строка пары — словарь, как у `st30_pravilo`: stupen, forma, h, rol, gruppa (ОПОРА: `lpc62k`, … `st`), konstr (`v25`…`v100` — общие деревья `T28ov{u}`, `b25`…`b100` — деревья своей бумаги
`T28ob{u}`, `0` — опора без деревьев), dev, full_a, full_b, t19. Правило:
1. Опора — одна из шести (`SIX`) на все три горизонта; `st` и `lpceg` в выбор не входят.
2. h5 и h22 — только общие деревья (`v`): допущенная пара с наименьшим dev; доля и форма — свои на горизонт. h1 — допущенная пара `v` или `b` с наименьшим dev; если общие деревья в пределах 0,1 % от неё — они.
3. Опора «полная» — допущенная пара на каждом из трёх горизонтов; из полных — наименьшее среднее по трём горизонтам отношение dev выбранной пары к dev HAR-J K14.
4. Полных нет — «цель не взята»: опора с наибольшим числом взятых целей из восьми (при равенстве — с меньшим средним отношением, затем по имени); на каждом горизонте у неё — лучшая по dev допущенная
   пара, а если допущенных нет — лучшая по dev из тех же видов; статус каждой пары — по её допуску.
Функции `only_six`, `pool_h`, `pick_row`, `rank_fallback` вызываются через модуль: тесты подменяют их мутантами.
"""
from __future__ import annotations

from . import st30_pravilo as R

SIX = ("lpc62k", "lpc62g", "lpc62m", "l0c62g", "lxc62g", "lxc62m")  # опоры выбора
SPRAVKI = ("lpceg", "st")  # справки: в выбор не входят
OPORY_K11 = SIX + SPRAVKI  # восемь опор карточки
HS = (1, 5, 22)
SHARES = (25, 50, 75, 100)
TIE = 0.001


def kind(r: dict) -> str:
    """`v` — общие деревья, `b` — деревья своей бумаги, `0` — опора без деревьев."""
    return r["konstr"][:1]


def only_six(rows: list) -> list:
    """Строки опор выбора: `st` и `lpceg` (и любая иная) отбрасываются."""
    return [r for r in rows if r["gruppa"] in SIX]


def pool_h(rows: list, o: str, h: int) -> list:
    """Пары опоры `o` на горизонте `h`: на h1 — общие и своей бумаги, на h5 и h22 — только общие деревья."""
    kinds = ("v", "b") if h == 1 else ("v",)
    return [r for r in rows if r["gruppa"] == o and r["h"] == h and kind(r) in kinds]


def best_of(pool: list, h: int) -> tuple:
    """(пара | None, допущена ли): лучшая по dev допущенная; на h1 общие деревья в пределах `TIE` от неё — вместо неё; допущенных нет — лучшая по dev из всех."""
    adm = [r for r in pool if r["dop"]]
    top = R.best(adm)
    if top is None:
        return R.best(pool), False
    if h == 1:
        near = R.best([r for r in adm if kind(r) == "v" and R.dev_of(r) <= R.dev_of(top) * (1.0 + TIE)])
        top = near or top
    return top, True


def goals_taken(r: dict, goals: dict) -> int:
    """Сколько целей горизонта пары взято (чтение А): full, 2019 и на h5, h22 — full+ (всего 2 + 3 + 3 = 8)."""
    return sum(R.le(R.full_of(r) if f == "full" else r["t19"], b) for _, f, b in R.checks(r["h"], goals))


def by_opora(rows: list, goals: dict) -> dict:
    """{опора: {h: {"row", "adm", "taken"}}} для шести опор, у которых есть пары на всех трёх горизонтах; `rows` — после `st30_pravilo.mark`."""
    rows, out = only_six(rows), {}
    for o in sorted({x["gruppa"] for x in rows}):
        per = {}
        for h in HS:
            row, adm = best_of(pool_h(rows, o, h), h)
            if row is not None:
                per[h] = {"row": row, "adm": adm, "taken": goals_taken(row, goals)}
        if len(per) == len(HS):
            out[o] = per
    return out


def ratio(per: dict, dev_ref: dict) -> float:
    """Среднее по трём горизонтам отношение dev пары к dev HAR-J K14."""
    return sum(R.dev_of(per[h]["row"]) / dev_ref[h] for h in HS) / len(HS)


def rank_fallback(by: dict, dev_ref: dict) -> str:
    """Полных опор нет: наибольшее число взятых целей, затем меньшее среднее отношение, затем имя."""
    return min(by, key=lambda o: (-sum(by[o][h]["taken"] for h in HS), ratio(by[o], dev_ref), o))


def pick_row(by: dict, o: str, h: int) -> dict:
    return by[o][h]


def choose_k11(rows: list, goals: dict, dev_ref: dict) -> dict:
    """{h: {"row", "status", "gruppa", "complete", "taken"}}: строки уже отмечены (`mark`). Нет ни одной опоры с парами на трёх горизонтах — row None."""
    by = by_opora(rows, goals)
    if not by:
        return {h: {"row": None, "status": R.NOT_TAKEN, "gruppa": None, "complete": False, "taken": 0} for h in HS}
    full = {o: p for o, p in by.items() if all(p[h]["adm"] for h in HS)}
    o = min(full, key=lambda x: (ratio(full[x], dev_ref), x)) if full else rank_fallback(by, dev_ref)
    out = {}
    for h in HS:
        c = pick_row(by, o, h)
        out[h] = {"row": c["row"], "status": R.TAKEN if c["row"]["dop"] else R.NOT_TAKEN, "gruppa": c["row"]["gruppa"], "complete": bool(full), "taken": c["taken"]}
    return out
