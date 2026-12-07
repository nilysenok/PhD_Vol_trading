"""Т-008, Л38: сетка круга 12 (CEL_KARTOCHKA.md, «Круг 12 — сетка разработки», объявлена 07.12.2026 до счёта) — семейства FA, FB, FC, FD, FE, только S4 на основе B4x = H4 p40 m3, отбор `lm63`, все точки с `dv`.
Сетку не менять после просмотра результатов. Имя: `<основа>[+mf{L}e][+mf{L}s{F %}][+mf{L}e50][+zr{M}|+zs{M}]+lm63top{N}w{Nu|S|S50}+dv`; FD (фильтр только на вход, число бумаг) — точки круга 11 (`cel_grid11.make`,
правило `cel_sel11`), остальные — `P12` (правила `cel_sel12`). Основа без дивидендов — имя без `+dv`, семейство `<FA>0` (для таблиц «рядом»; в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот).
Соседи для K: FA — шаг по M (5–8–17) при том же фильтре и режиме; FB — шаг по L (50–100–200) при тех же весах и замещении; FC — шаг по F при том же L и весах (0 — 0,25 — 0,5 — 1; крайние узлы — точки
`mfLh` и основа без фильтра, если они есть в реестре с теми же весами); FD — шаг по N при том же L (точка B4y — шаг по L); FE — шаг по L внутри своего вида и весов."""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid10 as G10  # noqa: E402
import cel_grid11 as G11  # noqa: E402

FAMILY_RU12 = {"FA": "замещение (zr, zs) при фильтре на вход", "FB": "веса по бумагам с сигналом (wS, wS50)", "FC": "мягкий фильтр (вес × F ниже средней)",
               "FD": "фильтр только на вход, шире по числу бумаг", "FE": "сочетания"}
B4X, B4Y = G11.B4X, G11.B4Y
S3_FIXED = G11.S3_FIXED
REF12 = "S4-H4-p40-m3-L-f0+mf100e+lm63top3wNu+dv"           # основа сравнения круга: открытие 48 (лучшая пара круга 11)
WTS_RU = {"Nu": "1/N", "S": "1/k", "S50": "1/k ≤ 50 %"}
DV_TEXT = "; дивиденд после налога зачислен (dv)"


@dataclass(frozen=True)
class P12(G11.P11):
    """Точка круга 12. sf = (L, F) — мягкий фильтр; e5 = (L, доля) — неполный вход; rep = (zr | zs, M) — замещение (пусто — без замещения); wm — веса: Nu | S | S50; фильтр `h`/`e` — поле `mf`."""
    sf: tuple = ()
    e5: tuple = ()
    rep: tuple = ()
    wm: str = "Nu"

    @property
    def wts(self):
        return WTS_RU[self.wm]


def pct(x):
    return f"{round(100 * x)}"


def make12(spec, fam, wm="Nu", mf=(), sf=(), e5=(), rep=(), n=3, dv="dv"):
    """P12 (dv = '' — основа без дивидендов, семейство `<fam>0`)."""
    strat, tf, a, b, f = spec
    stem = G4.stem(*spec)
    rule = (f"+mf{mf[0]}{mf[1]}" if mf else "") + (f"+mf{sf[0]}s{pct(sf[1])}" if sf else "") + (f"+mf{e5[0]}e{pct(e5[1])}" if e5 else "") + (f"+{rep[0]}{rep[1]}" if rep else "")
    nm = f"{stem}{rule}+lm63top{n}w{wm}"
    parts = [f"p={a}; m={b}"]
    parts += [f"фильтр на вход: IMOEX прошлой сессии выше SMA {mf[0]}"] if mf else []
    parts += [f"мягкий фильтр: IMOEX ниже SMA {sf[0]} — вес × {sf[1]}"] if sf else []
    parts += [f"неполный вход: IMOEX ниже SMA {e5[0]} — вход с весом × {e5[1]}"] if e5 else []
    parts += [("приоритет ранга" if rep[0] == "zr" else "держит место до выхода") + f" (замещение, первые {rep[1]} по рангу)"] if rep else []
    parts += [f"отбор: топ-{n}, моментум 63 сес.", f"веса {WTS_RU[wm]}"] + ([DV_TEXT[2:]] if dv else [])
    cx = 1 + 1 + int(bool(mf)) + int(bool(sf)) + int(bool(e5)) + int(bool(rep)) + int(wm != "Nu")
    return P12(name=nm + ("+dv" if dv else ""), strat=strat, fam=fam if dv else fam + "0", base=nm if dv else stem, tf=tf, a=a, b=b, filt="f0", opts=G2.opts(top=n, **({"wts": "N"} if wm == "Nu" else {})),
               lm=63, sel="M", per="M", src=nm if dv else "", dv=dv, r9="dv" if dv else "", desc="; ".join(parts), cx=cx, mf=mf, rule=rule, sf=sf, e5=e5, rep=rep, wm=wm)


def fd_point(spec, length, n):
    """FD: точка круга 11 (`mf{L}e`, отбор N, веса 1/N); есть в реестре — берётся оттуда."""
    return G11.make(spec, "FD", f"+mf{length}e", n, mf=(length, "e"), desc=f"фильтр рынка: IMOEX прошлой сессии выше SMA {length}; режим e")


def to_base(p):
    """Та же точка без дивидендов (семейство `<fam>0`)."""
    stem = G4.stem(p.strat, p.tf, p.a, p.b, "f0")
    return replace(p, name=p.name[:-3], fam=p.fam + "0", base=stem, src="", dv="", r9="", desc=p.desc.replace(DV_TEXT, ""))


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    have = {p.name for p in G11.krug11()} | set(G10.all_by_name10())
    nodes, nb, new = {f: [] for f in FAMILY_RU12}, {}, {}

    def add(p):
        nodes[p.fam].append(p.name)
        if p.name not in have:
            new.setdefault(p.name, p)
        return p.name

    for flt in (0, 50, 100, 200):                                                    # FA
        items = [((flt, mode, mx), add(make12(B4X, "FA", mf=(flt, "e") if flt else (), rep=(mode, mx)))) for mx in (5, 8, 17) for mode in ("zr", "zs")]
        G2._link(nb, items, [None, None, [5, 8, 17]])
    items = [((wm, rep, length), add(make12(B4X, "FB", wm=wm, mf=(length, "e"), rep=rep))) for wm in ("S", "S50") for rep in ((), ("zr", 8)) for length in (50, 100, 200)]    # FB
    G2._link(nb, items, [None, None, [50, 100, 200]])
    items = []                                                                       # FC
    for length in (50, 100, 200):
        for f in (0.25, 0.5):
            for wm in ("Nu", "S"):
                items.append(((length, wm, f), add(make12(B4X, "FC", wm=wm, sf=(length, f)))))
        for wm in ("Nu", "S"):
            for f, p in ((0.0, make12(B4X, "FC", wm=wm, mf=(length, "h"))), (1.0, make12(B4X, "FC", wm=wm))):
                if p.name in have:
                    items.append(((length, wm, f), p.name))
    G2._link(nb, items, [None, None, [0.0, 0.25, 0.5, 1.0]])
    items = [((length, n), add(fd_point(B4X, length, n))) for length, ns in ((50, (3, 4, 5)), (100, (2, 4, 5)), (200, (4,))) for n in ns]    # FD
    G2._link(nb, items, [None, [2, 3, 4, 5]])
    y50, y100 = add(fd_point(B4Y, 50, 3)), fd_point(B4Y, 100, 3).name
    G2._link(nb, [((50,), y50), ((100,), y100)], [[50, 100, 200]])
    items = [(("e50", wm, length), add(make12(B4X, "FE", wm=wm, e5=(length, 0.5)))) for wm in ("Nu", "S") for length in (50, 100, 200)]       # FE
    items += [(("s50", "S", length), add(make12(B4X, "FE", wm="S", sf=(length, 0.5), rep=("zr", 8)))) for length in (50, 100, 200)]
    G2._link(nb, [((x[0][0], x[0][1], x[0][2]), x[1]) for x in items], [None, None, [50, 100, 200]])
    pts = list(new.values())
    bases = {}
    for p in pts:
        q = to_base(p)
        if q.name not in have:
            bases.setdefault(q.name, q)
    return pts, list(bases.values()), nb, nodes


_CACHE = {}


def _get():
    if "b" not in _CACHE:
        _CACHE["b"] = build()
    return _CACHE["b"]


def krug12():
    """Строки круга 12 по номерам: новые точки с `dv`, затем основы без дивидендов."""
    new, bases, _, _ = _get()
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name12():
    """Точки двенадцати кругов по имени; двойники `exd` точек с `dv` круга 12 — в открытии ворот (не в реестре)."""
    out = {**G11.all_by_name11(), **{p.name: p for p in krug12()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


if __name__ == "__main__":
    g = krug12()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G11.all_by_name11()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU12}
    assert cnt == {"FA": 24, "FB": 12, "FC": 12, "FD": 8, "FE": 9}, cnt
    print(len(g), "строк круга 12;", cnt, "новых с dv:", len(dv_points()))
