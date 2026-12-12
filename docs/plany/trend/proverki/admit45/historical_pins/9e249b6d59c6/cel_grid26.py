"""Т-009, Л58: сетка круга 26 (CEL_KARTOCHKA.md, «Круг 26 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства VA–VC, только S4; все точки с `dv`; 3 + 2 + 3 = 8 сочетаний, из них одно (S4c + `xd`) уже
в реестре (круг 25, `ch126` на S4ux): оно не пересчитывается, в VA — узел по имени; новых точек с `dv` семь. Сетку не менять после просмотра.
Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`; S4c = S4u с составным рангом `ch126` (круг 25). Основа без дивидендов — имя без `+dv`, семейство `<VA>0`. Двойник `exd` — имя с `+exd` (только в
открытии ворот). Правила считает `cel_sel25` (P25 — расширение `cel_sel26` для точек P26).
VA (Г51): S4c с весами `wS50` вместо `wNu` (круг 17: вес 1/k по k занятым местам, не больше 50 % на бумагу); S4c + `xd` (= UB02 круга 25); S4c + `xd` + `wS50`. Соседи — между собой.
VB (Г52): `c3` — среднее трёх перцентильных мест: `hh126`, доходность за 63 сес., остаточный моментум `rb126` (круг 19); `cq126` — среднее двух мест: `hh126` и `rb126`; на S4u. Соседи — между собой.
VC (Г53): `chA.B` — среднее двух мест: `hhA` и доходность за B сес.: (63; 63), (126; 126), (189; 63) на S4u (`ch126` = `ch126.63` — S4c). Соседи — между собой и S4c.
Место — как у `cel_sel20.pct_places`, среди бумаг, у которых есть ВСЕ слагаемые. Основа для условия на долю прибыльных дней — S4u у всех точек (поле `bs`; карточка: «не меньше 0,1 п. п. к S4u»); рядом печатается S4c.
Имя точки — S4u (или S4ux) с заменой `dm63` на код ранга и, при `wS50`, `top3wNu` на `top3wS50`."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_grid25 as G25  # noqa: E402

FAMILY_RU26 = {"VA": "S4c с разделом капитала (wS50) и xd", "VB": "тройной составной ранг c3 и пара hh126 + rb126 (cq126)", "VC": "соседние пары окон составного ранга (chA.B)"}
S4U, S4UX, S3H, S4H = G25.S4U, G25.S4UX, G25.S3H, G25.S4H
S4C = S4U.replace("dm63", "ch126")
S4CX = S4UX.replace("dm63", "ch126")                                              # = UB02 круга 25: уже в реестре
RANK_RU26 = {"c3": "ранг — среднее перцентильных мест: близости к максимуму за 126 сес. (цена закрытия прошлой сессии / наибольшая за 126 сес.), доходности за 63 сес. и остаточного моментума за 126 сес. "
                   "(доходность минус бета × доходность IMOEX, бета — за 126 сес.); место — среди бумаг, у которых есть все три значения",
             "cq": "ранг — среднее перцентильных мест: близости к максимуму за 126 сес. и остаточного моментума за 126 сес. (доходность минус бета × доходность IMOEX, бета — за 126 сес.); место — среди бумаг с обоими значениями",
             "ch": "ранг — среднее перцентильных мест: близости к максимуму за {a} сес. (цена закрытия прошлой сессии / наибольшая за {a} сес.) и доходности за {b} сес."}
# узлы по порядку номеров: (семейство, основа, код ранга, веса); None вместо кода — точка уже в реестре (S4c + xd)
NODES = [("VA", S4U, "ch126", "S50"), ("VA", S4UX, None, "Nu"), ("VA", S4UX, "ch126", "S50"),
         ("VB", S4U, "c3", "Nu"), ("VB", S4U, "cq126", "Nu"),
         ("VC", S4U, "ch63.63", "Nu"), ("VC", S4U, "ch126.126", "Nu"), ("VC", S4U, "ch189.63", "Nu")]
LINKS = {"VA": [], "VB": [], "VC": [S4C]}                                          # внешние соседи семейства (точки прежних кругов)


@dataclass(frozen=True)
class P26(G25.P25):
    """Точка круга 26: точка круга 25 с рангом `chA.B`/`c3`/`cq`: ch — окно A близости к максимуму; cr — окно B доходности (у новых `chA.B` задано всегда); cm — `c3` (три места: hh, доходность 63, остаточный моментум 126) | `cq` (hh и остаточный 126)."""
    cm: str = ""
    cr: int = 0


def to26(p, **kw):
    """P26 из точки P25 / P24 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G25.P25) if hasattr(p, f.name)}
    d.update(kw)
    return P26(**d)


def parse_code(code):
    """Код ранга → поля P26: `c3` | `cq126` | `chA.B` | `ch126` (B = 63)."""
    if code == "c3":
        return {"ch": 126, "cm": "c3"}, "c3"
    if code == "cq126":
        return {"ch": 126, "cm": "cq"}, "cq"
    a, _, b = code[2:].partition(".")
    return {"ch": int(a), "cr": int(b)}, "ch"                                   # окно доходности задано всегда (63 тоже): точка идёт через `cel_sel26`


def make26(fam, base, code, wm="Nu"):
    """Точка круга 26 с `dv`: основа base (S4u | S4ux), код ранга code, веса wm (Nu | S50); основа для условия на долю — S4u."""
    if code == "ch126":
        return to26(G25.make25(fam, base, code, wm), bs=S4U)                          # S4c и S4c + wS50: построитель круга 25
    kw, kind = parse_code(code)
    p = G19.to19(G16.base_point(base), bs=base)
    nm, d = p.name[:-3].replace("+dm63a63", f"+{code}a63"), p.desc.replace("ранг — доходность за 63 сес.", RANK_RU26[kind].format(a=kw["ch"], b=kw.get("cr") or 63))
    assert nm != p.name[:-3] and d != p.desc and f"+{code}a63" in nm and wm == "Nu", (base, code, wm)
    return to26(p, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=p.cx + 1, bs=S4U, rk=f"{code}a63", **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU26}, {}
    for fam, base, code, wm in NODES:
        n = S4CX if code is None else make26(fam, base, code, wm).name
        nodes[fam].append(n)
        if code is not None:
            new.setdefault(n, make26(fam, base, code, wm))
    nb = {}
    for fam, names in nodes.items():
        nb.update({n: [x for x in names if x != n] + LINKS[fam] for n in names})      # соседи — между собой (и, у VC, S4c)
    pts, bases = list(new.values()), {}
    for p in pts:
        q = G13.to_base13(p)
        bases.setdefault(q.name, q)
    return pts, list(bases.values()), nb, nodes


_CACHE = {}


def _get():
    if "b" not in _CACHE:
        _CACHE["b"] = build()
    return _CACHE["b"]


def krug26():
    """Строки круга 26 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name26():
    """Точки двадцати шести кругов по имени; двойники `exd` точек с `dv` круга 26 — в открытии ворот (не в реестре)."""
    out = {**G25.all_by_name25(), **{p.name: p for p in krug26()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4u (поле `bs`); у основ (S4u, S4c) — None."""
    return None if name in (S4U, S4C) else S4U


if __name__ == "__main__":
    g = krug26()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G25.all_by_name25()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU26}
    assert cnt == {"VA": 3, "VB": 2, "VC": 3} and S4CX in G25.all_by_name25(), cnt
    print(len(g), "строк круга 26;", cnt, "новых с dv:", len(dv_points()), "макс. длина имени:", max(len(p.name) for p in g))
