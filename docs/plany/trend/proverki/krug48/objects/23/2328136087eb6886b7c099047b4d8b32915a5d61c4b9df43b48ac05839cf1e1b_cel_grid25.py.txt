"""Т-009, Л57: сетка круга 25 (CEL_KARTOCHKA.md, «Круг 25 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства UA–UC, только S4; все точки с `dv`; 3 + 2 + 3 = 8 сочетаний. Сетку не менять после просмотра.
Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S4ux = S4u с `xd`; S4h = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+hh126a63top3wNu+dv` (круг 24, не узел круга 25). Основа без дивидендов — имя без `+dv`,
семейство `<UA>0` (для таблиц «рядом»; в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила считает `cel_sel25` (P25).
UA (Г48): S4h + `xd` (`…+uDN50+xd+hh126a63top3wNu+dv`); S4h с весами `wS50` вместо `wNu` (круг 17: капитал делится между бумагами отбора с СИГНАЛОМ — вес 1/k по k занятым местам, не больше 50 % на бумагу; `…top3wS50+dv`);
  S4h + `xd` + `wS50`. Соседи — между собой (каждая точка — сосед двух других).
UB (Г49): `ch126` — среднее двух перцентильных мест по бумагам (формула места — как у составного ранга круга 20, `cel_sel20.pct_places`): места по `hh126` и по доходности за 63 сессии; условие `a63` — как у основы;
  × {S4u; S4ux} = 2. Соседи — между собой.
UC (Г50): `hh63`, `hh189` на S4u (ранг как `hh126` круга 24, другое окно); `hh126` без `mf100e50` (`S4-H4-p40-m3-L-f0+uDN50+hh126a63top3wNu+dv`, собственная мера). Соседи `hh63`, `hh189`: друг друга и S4h (`hh126` круга 24).
Основа для условия на долю прибыльных дней — S4u, у точек с `xd` — S4ux (поле `bs`). Имя точки — основа с заменой `dm63` на код ранга и, при `wS50`, `top3wNu` на `top3wS50`."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_grid21 as G21  # noqa: E402
import cel_grid24 as G24  # noqa: E402

FAMILY_RU25 = {"UA": "ранг hh126 с xd и с разделом капитала (wS50)", "UB": "составной ранг hh126 + доходность 63 (ch126)", "UC": "соседние окна hh и без фильтра рынка"}
S4U, S4UX, S3F, S3X, RANK_TAG = G24.S4U, G24.S4UX, G24.S3F, G24.S3X, G19.RANK_TAG
S3H = "S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv"
S4H = "S4-H4-p40-m3-L-f0+mf100e50+uDN50+hh126a63top3wNu+dv"
BASES25 = (S4U, S4UX)
# узлы по порядку номеров: (семейство, основа, код ранга, веса, без `mf100e50`)
NODES = [("UA", S4UX, "hh126", "Nu", False), ("UA", S4U, "hh126", "S50", False), ("UA", S4UX, "hh126", "S50", False),
         ("UB", S4U, "ch126", "Nu", False), ("UB", S4UX, "ch126", "Nu", False),
         ("UC", S4U, "hh63", "Nu", False), ("UC", S4U, "hh189", "Nu", False), ("UC", S4U, "hh126", "Nu", True)]
LINKS = {"UA": [], "UB": [], "UC": [S4H]}                                           # внешние соседи семейства (точки прежних кругов)
RANK_RU = {"hh": "ранг — близость к годовому максимуму: цена закрытия прошлой сессии / наибольшая цена закрытия за {n} сес. по прошлую включительно (история короче {n} сес. — бумага не в ранге)",
           "ch": "ранг — среднее перцентильных мест: близости к максимуму за {n} сес. (цена закрытия прошлой сессии / наибольшая за {n} сес.) и доходности за 63 сес."}
WS50_RU = "; веса по бумагам с сигналом: 1/k, не больше 50 % на бумагу"
NOMF_RU = "нет неполного входа (фильтр рынка не применяется)"


@dataclass(frozen=True)
class P25(G24.P24):
    """Точка круга 25: точка круга 24 (основа `bs`) с рангом `chW` — ch: окно W близости к максимуму в составном ранге (0 — нет); `hhW` — поле hh, веса — поле wm (`Nu` | `S50`), нет `mf100e50` — e5 = ()."""
    ch: int = 0


def to25(p, **kw):
    """P25 из точки P24 / P23 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G24.P24) if hasattr(p, f.name)}
    d.update(kw)
    return P25(**d)


def make25(fam, base, code, wm="Nu", nomf=False):
    """Точка круга 25 с `dv`: основа base (S4u | S4ux), ранг code (hhW | chW), веса wm (Nu | S50), nomf — без `mf100e50`."""
    p = G19.to19(G16.base_point(base), bs=base)
    kind, w = code[:2], int(code[2:])
    nm, d = p.name[:-3].replace("+dm63a63", f"+{code}a63"), p.desc.replace("ранг — доходность за 63 сес.", RANK_RU[kind].format(n=w))
    kw = {kind: w, "rk": f"{code}a63"}
    if wm == "S50":
        nm, d, kw["wm"] = nm.replace("top3wNu", "top3wS50"), d.replace("; веса 1/N", WS50_RU), "S50"
    if nomf:
        nm, d = nm.replace("+mf100e50", ""), d.replace(G21.MF_RU, NOMF_RU)
        kw.update(e5=(), rule=p.rule.replace("+mf100e50", ""))
    assert nm != p.name[:-3] and d != p.desc and f"+{code}a63" in nm and (wm == "Nu" or "wS50" in nm) and (not nomf or "mf100e50" not in nm), (base, code, wm, nomf)
    return to25(p, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=p.cx + 1 + (wm == "S50") - nomf, bs=base, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU25}, {}
    for fam, base, code, wm, nomf in NODES:
        p = make25(fam, base, code, wm, nomf)
        nodes[fam].append(p.name)
        new.setdefault(p.name, p)
    nb = {}
    for fam, names in nodes.items():
        if len(names) > 1 and fam != "UC":
            nb.update({n: [x for x in names if x != n] for n in names})                    # UA, UB: каждая точка — сосед остальных
    uc = [n for n in nodes["UC"] if new[n].e5]                                            # UC: hh63, hh189 — друг друга и S4h; без `mf100e50` — соседей нет
    nb.update({n: [x for x in uc if x != n] + LINKS["UC"] for n in uc})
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


def krug25():
    """Строки круга 25 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name25():
    """Точки двадцати пяти кругов по имени; двойники `exd` точек с `dv` круга 25 — в открытии ворот (не в реестре)."""
    out = {**G24.all_by_name24(), **{p.name: p for p in krug25()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки (S4u, S4ux) — поле `bs`; у основ — None."""
    return None if name in BASES25 else all_by_name25()[name].bs


if __name__ == "__main__":
    g = krug25()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G24.all_by_name24()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU25}
    assert cnt == {"UA": 3, "UB": 2, "UC": 3}, cnt
    print(len(g), "строк круга 25;", cnt, "новых с dv:", len(dv_points()), "макс. длина имени:", max(len(p.name) for p in g))
