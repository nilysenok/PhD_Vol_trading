"""Т-009, Л59: сетка круга 27 (CEL_KARTOCHKA.md, «Круг 27 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства WA–WC, только S4, от основы S4w; все точки с `dv`; 2 + 3 + 2 = 7 сочетаний. Сетку не менять после просмотра.
Основа S4w = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+ch126a63top3wS50+dv` (круг 26, VA01): три места, ранг `ch126` (среднее мест `hh126` и доходности за 63 сес.), условие `a63`, веса `wS50`. Основа без дивидендов — имя без `+dv`,
семейство `<WA>0`. Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила считает `cel_sel25` (P25) с ветками `cel_sel27` (P27: `nP`, `p67` / `p33`).
WA (Г54): `top2`, `top4` — число мест (веса `wS50`: 1/k по k занятым местам, не больше 50 %: наибольший вес бумаги при N = 2 и N = 4 одинаков — 0,5). Соседи — между собой.
WB (Г55): условие `nP` вместо `a63`, P {85; 90}: на пересмотре бумага с местом по рангу допускается, только если закрытие прошлой сессии ≥ P % наибольшего закрытия за 126 сес. по прошлую включительно (`cel_sel24.hh_scores`);
  проверка — только на пересмотре, как у `a63`; место бумаги, опустившейся ниже порога в течение месяца, остаётся за ней; не прошедшая бумага не заменяется (место пусто). `a126` — то же условие `a`, что у `a63`
  (доходность выше накопленной ставки), окно 126 сес. Соседи: `n85`, `n90` — между собой; у `a126` соседей нет (собственная мера).
WC (Г56): `ch126p67` — место = 2/3 × место по `hh126` + 1/3 × место по доходности за 63 сес.; `ch126p33` — 1/3 и 2/3; места — среди бумаг с обоими значениями (как у `ch126`). Соседи — между собой и S4w.
Основа для условия на долю прибыльных дней — S4w у всех точек (поле `bs`; карточка: «не меньше 0,1 п. п. к S4w»)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid26 as G26  # noqa: E402

FAMILY_RU27 = {"WA": "число мест (top2, top4) при S4w", "WB": "условие входа nP / a126 вместо a63", "WC": "соотношение слагаемых составного ранга (p67, p33)"}
S4U, S4C, S3H, S4H = G26.S4U, G26.S4C, G26.S3H, G26.S4H
S4W = S4C.replace("top3wNu", "top3wS50")
assert S4W == "S4-H4-p40-m3-L-f0+mf100e50+uDN50+ch126a63top3wS50+dv"
# узлы по порядку номеров: (семейство, вид правила, аргумент)
NODES = [("WA", "top", 2), ("WA", "top", 4), ("WB", "n", 85), ("WB", "n", 90), ("WB", "a", 126), ("WC", "p", 67), ("WC", "p", 33)]
LINKS = {"WA": [], "WB": [], "WC": [S4W]}                                         # внешние соседи семейства (точки прежних кругов)
ABS_RU = "проходит при доходности за 63 сес. выше накопленной ставки"
RANK_RU = "ранг — среднее перцентильных мест: близости к максимуму за 126 сес. (цена закрытия прошлой сессии / наибольшая за 126 сес.) и доходности за 63 сес."


@dataclass(frozen=True)
class P27(G26.P26):
    """Точка круга 27: точка круга 26 с условием `nP` (nq — P, % от наибольшего закрытия за 126 сес.; 0 — нет, условие `a`) и весом места по `hh126` в составном ранге (pw — 67 | 33 процента от 100, т. е. 2/3 | 1/3; 0 — поровну)."""
    nq: int = 0
    pw: int = 0


def to27(p, **kw):
    """P27 из точки P26 / P25 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G26.P26) if hasattr(p, f.name)}
    d.update(kw)
    return P27(**d)


def make27(fam, kind, arg):
    """Точка круга 27 с `dv`: kind — top (arg мест) | n (nP, arg = P) | a (окно условия `a`, arg) | p (вес места `hh126` arg % ≈ 2/3 | 1/3)."""
    w = G26.make26("VA", G26.S4U, "ch126", "S50")                                   # S4w
    assert w.name == S4W
    nm, d, kw = w.name[:-3], w.desc, {}
    if kind == "top":
        nm, d, kw["opts"] = nm.replace("top3", f"top{arg}"), d.replace("отбор: топ-3", f"отбор: топ-{arg}"), G2.opts(top=arg, wts="N")
    elif kind == "n":
        nm, d = nm.replace("ch126a63", f"ch126n{arg}"), d.replace(ABS_RU, f"проходит, если закрытие прошлой сессии не ниже {arg} % наибольшего закрытия за 126 сес. (проверка на пересмотре)")
        kw.update(nq=arg, la=0, rk=f"ch126n{arg}")
    elif kind == "a":
        nm, d = nm.replace("ch126a63", f"ch126a{arg}"), d.replace(ABS_RU, f"проходит при доходности за {arg} сес. выше накопленной ставки")
        kw.update(la=arg, rk=f"ch126a{arg}")
    else:
        a, b = {67: ("2/3", "1/3"), 33: ("1/3", "2/3")}[arg]
        rk = f"ранг — сумма перцентильных мест с весами: близости к максимуму за 126 сес. (цена закрытия прошлой сессии / наибольшая за 126 сес.) — {a}, доходности за 63 сес. — {b}"
        nm, d = nm.replace("ch126a63", f"ch126p{arg}a63"), d.replace(RANK_RU, rk)
        kw.update(pw=arg, rk=f"ch126p{arg}a63")
    assert nm != w.name[:-3] and d != w.desc, (kind, arg)
    return to27(w, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=w.cx + 1, bs=S4W, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU27}, {}
    for fam, kind, arg in NODES:
        p = make27(fam, kind, arg)
        nodes[fam].append(p.name)
        new.setdefault(p.name, p)
    nb = {}
    for fam, names in nodes.items():
        if len(names) > 1 and fam != "WB":
            nb.update({n: [x for x in names if x != n] + LINKS[fam] for n in names})   # WA — между собой; WC — между собой и S4w
    two = nodes["WB"][:2]
    nb.update({n: [x for x in two if x != n] for n in two})                           # WB: n85 и n90 — друг друга; a126 — без соседей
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


def krug27():
    """Строки круга 27 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name27():
    """Точки двадцати семи кругов по имени; двойники `exd` точек с `dv` круга 27 — в открытии ворот (не в реестре)."""
    out = {**G26.all_by_name26(), **{p.name: p for p in krug27()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug27()
    assert len({p.name for p in g}) == len(g) == 14 and not ({p.name for p in g} & set(G26.all_by_name26()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU27}
    assert cnt == {"WA": 2, "WB": 3, "WC": 2} and S4W in G26.all_by_name26(), cnt
    print(len(g), "строк круга 27;", cnt, "новых с dv:", len(dv_points()), "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.o("top"), p.la, p.nq, p.pw)
