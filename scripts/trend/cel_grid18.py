"""Т-009, Л47: сетка круга 18 (CEL_KARTOCHKA.md, «Круг 18 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства MA–MD; все точки с `dv`; 12 + 4 + 4 + 4 = 24 сочетания. Сетку не менять после просмотра.
Основы — как в круге 17: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S4ux = S4u с `xd`, S3f = `S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv`, S3x = S3f с `xd`. Основа без дивидендов — имя без `+dv`,
семейство `<MA>0` (для таблиц «рядом»; в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила считает `cel_sel18` (P18).
MA (S3): ансамбль по длине канала — участники N из наборов {40; 50; 60}, {45; 50; 55}, {50; 75; 100} (M = N у каждого); вес места 1/3 × доля длинных участников (`eg`) либо 1/3 при хотя бы одном длинном (`ea`);
  с `xd` выход каждого участника — на последнем баре сессии: `S3-H1-NE40.50.60-MN-L-f0[+xd]+eg+dm63a63top3wNu+dv`. Соседи — три набора друг для друга (каждый с двумя другими) при том же весе и режиме выхода.
  Справочные строки `MAu` — каждый участник отдельно (N 40, 45, 50, 55, 60, 75, 100 с тем же режимом выхода), которых нет в реестре (имена прежних точек — `S3-H1-N{N}-MN-L-f0[+xd]+dm63a63top3wNu+dv`); в кандидаты не идут.
MB (S4): участники — полоса H4 p40 m3 и каналы H1 N из {50} либо {40; 50; 60}; вес места 1/3 × доля длинных участников (`ug`); фильтр `mf100e50` — на каждый вход участника (его доля входит с множителем 0,5 при индексе
  ниже средней на баре его входа); с `xd` выход каждого участника — на последнем баре сессии: `S4-H4-p40-m3-L-f0+mf100e50+ug50[+xd]+dm63a63top3wNu+dv`. Соседи — два набора каналов друг для друга при том же режиме выхода.
MC: `ks` — `…+ks+dm63a63top3wNu+dv` на S4u, S4ux, S3f, S3x: выпавшая из отбора бумага остаётся до собственного сигнала выхода; новая бумага отбора — когда место свободно (мест три). Соседей нет (K_k = мера точки).
MD: число бумаг {1; 2} (вес 1/n, одна бумага — 50 % капитала): `…+dm63a63top{n}wNu+dv` на S4u и S3x. Соседи — шаг по числу бумаг (1 — 2 — 3 (основа))."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid14 as G14  # noqa: E402
import cel_grid15 as G15  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid17 as G17  # noqa: E402

FAMILY_RU18 = {"MA": "S3: ансамбль по длине канала", "MB": "S4: градация сигналов (полоса и каналы)", "MC": "удержание выпавшей из отбора бумаги до своего выхода (ks)", "MD": "одна и две бумаги вместо трёх"}
S4U, S4UX, S3F, S3X, BASES, RANK_TAG = G17.S4U, G17.S4UX, G17.S3F, G17.S3X, G17.BASES, G17.RANK_TAG
MA_SETS, MB_SETS, MAU_N, MD_N = ((40, 50, 60), (45, 50, 55), (50, 75, 100)), ((50,), (40, 50, 60)), (40, 45, 50, 55, 60, 75, 100), (1, 2)
EW_RU = {"g": "вес места × доля длинных участников", "a": "полный вес места, если длинный хоть один участник"}
MAU = "MAu"


@dataclass(frozen=True)
class P18(G17.P17):
    """Точка круга 18: точка круга 15–17 (основа `bs`) с одним правилом. ens — длины канала участников ансамбля S3 (MA), ew — `g` (доля длинных) | `a` (хоть один); ug — длины каналов H1 участников S4 рядом с
    полосой (MB; `dn` у такой точки 0); ks — удержание до собственного выхода (MC); число бумаг — `o('top')` (MD)."""
    ens: tuple = ()
    ew: str = ""
    ug: tuple = ()
    ks: bool = False


def to18(p, **kw):
    """P18 из точки P15 / P16 / P17 (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G17.P17) if hasattr(p, f.name)}
    d.update(kw)
    return P18(**d)


def s3_point(fam, n=50, xe="", top=3, name_tag=""):
    """P15 для S3 с каналом N (M = N), `xd` (xe) и числом мест top; name_tag — правило перед рангом (`+eg`, `+ks`); имя — `S3-H1-N{n}-MN-L-f0[+xd][tag]+dm63a63top{top}wNu+dv`."""
    spec = ("S3", "H1", n, 1, "f0")
    p, stem = G13.make13(spec, fam), G4.stem(*spec)
    rk = G15.rank_tag(63, 63, 0, 0)
    nm = f"{stem}{'+' + xe if xe else ''}{name_tag}+{rk}top{top}wNu"
    parts = [f"N={n}; M={n}"] + ([G15.xe_ru(xe)] if xe else []) + [f"отбор: топ-{top}, {G15.rank_ru(63, 0, 0)}; пересмотр: месяц", "веса 1/N", "дивиденд после налога зачислен (dv)"]
    d = {f.name: getattr(p, f.name) for f in fields(G13.P13)}
    d.update(name=nm + "+dv", base=nm, src=nm, desc="; ".join(parts), cx=2 + bool(xe), rk=rk, rule=f"+{xe}" if xe else "", opts=G2.opts(top=top, wts="N"))
    return G15.P15(**d, rw=63, cd=0, dn=0, xe=xe, pu=0, pq=0)


def retag(p, bs, fam, tag="", desc="", cx=1, top=0, **kw):
    """P18 от точки p (с `dv`): правило `tag` ставится перед рангом; desc — описание правила (перед описанием отбора); top — другое число бумаг; kw — поля правила."""
    nm = p.name[:-3].replace(RANK_TAG, f"{tag}{RANK_TAG}")
    d = p.desc.replace("отбор:", desc + "; отбор:", 1) if desc else p.desc
    if top:
        nm, d = nm.replace("top3", f"top{top}"), d.replace("топ-3", f"топ-{top}").replace("веса 1/N", f"вес 1/{top}" + ("; одна бумага — 50 % капитала" if top == 1 else ""))
        kw["opts"] = G2.opts(top=top, wts="N")
    return to18(p, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=p.cx + cx, bs=bs, **kw)


def make_ma(ens, ew, xe):
    """MA: ансамбль S3 по длине канала — участники ens, вес `ew`, выход участников — `xd` (xe) либо по сигналу."""
    n0, tag = sorted(ens)[len(ens) // 2], f"+e{ew}"
    desc = f"ансамбль по длине канала: участники N = {', '.join(map(str, ens))} (M = N у каждого); {EW_RU[ew]}" + ("; выход каждого участника — на последнем баре сессии" if xe else "")
    q = retag(s3_point("MA", n0, xe), S3X if xe else S3F, "MA", tag, desc, 2, ens=tuple(ens), ew=ew)
    nm = q.name[:-3].replace(f"-N{n0}-", f"-NE{'.'.join(map(str, ens))}-")
    return replace(q, name=nm + "+dv", base=nm, src=nm)


def make_mb(chans, xe):
    """MB: градация сигналов S4 — участники полоса и каналы chans; вес места 1/3 × доля длинных участников; неполный вход `mf100e50` — на каждый вход участника."""
    p = G15.make15("MB", e5=(100, 0.5), dn=0, xe=xe)
    desc = f"градация сигналов: участники — полоса и каналы H1 N = {', '.join(map(str, chans))}; вес места × доля длинных участников; неполный вход — на каждый вход участника" + ("; выход каждого участника — на последнем баре сессии" if xe else "")
    q = retag(to18(p, bs=S4UX if xe else S4U), S4UX if xe else S4U, "MB", "", desc, 2, ug=tuple(chans))
    nm = q.name[:-3].replace("+mf100e50", f"+mf100e50+ug{'.'.join(map(str, chans))}")
    return replace(q, name=nm + "+dv", base=nm, src=nm)


def make_mc(base):
    """MC: основа S4u / S4ux / S3f / S3x с удержанием `ks`."""
    return retag(G16.base_point(base), base, "MC", "+ks", "удержание: выпавшая из отбора бумага остаётся до собственного сигнала выхода; новая бумага отбора — когда место свободно (мест три)", ks=True)


def make_md(base, top):
    """MD: основа S4u / S3x с числом бумаг top (вес 1/top, одна бумага — 50 % капитала)."""
    return retag(G16.base_point(base), base, "MD", "", f"число бумаг {top}", top=top)


def make_mau(n, xe):
    """Справочная строка MAu: один участник — S3 с каналом N (M = N), режим выхода — xe; основа — S3f / S3x."""
    p = s3_point(MAU, n, xe)
    return to18(p, bs=S3X if xe else S3F)


def link_all(nb, names):
    """Соседи «друг для друга»: каждая точка — с остальными."""
    for n in names:
        nb[n] = [x for x in names if x != n]


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]}, справочные точки MAu)."""
    nodes, nb, new, ref = {f: [] for f in FAMILY_RU18}, {}, {}, {}

    def add(p):
        nodes[p.fam].append(p.name)
        new.setdefault(p.name, p)
        return p.name

    for xe in ("", "xd"):                                                                                      # MA: вес × режим выхода; три набора друг для друга
        for ew in ("g", "a"):
            link_all(nb, [add(make_ma(s, ew, xe)) for s in MA_SETS])
    for xe in ("", "xd"):                                                                                      # MB
        link_all(nb, [add(make_mb(c, xe)) for c in MB_SETS])
    for b in BASES.values():                                                                                   # MC
        add(make_mc(b))
    for b in (S4U, S3X):                                                                                       # MD: 1 — 2 — 3 (основа)
        G14.link(nb, [add(make_md(b, n)) for n in MD_N] + [b])
        nb.pop(b)
    have = set(G17.all_by_name17())
    for n in MAU_N:                                                                                            # MAu: участники ансамблей, которых нет в реестре
        for xe in ("", "xd"):
            p = make_mau(n, xe)
            if p.name not in have:
                ref[p.name] = p
    pts = list(new.values())
    bases = {}
    for p in pts:
        q = G13.to_base13(p)
        bases.setdefault(q.name, q)
    return pts + list(ref.values()), list(bases.values()), nb, nodes, list(ref.values())


_CACHE = {}


def _get():
    if "b" not in _CACHE:
        _CACHE["b"] = build()
    return _CACHE["b"]


def krug18():
    """Строки круга 18 по номерам: новые точки с `dv` (узлы семейств, затем справочные MAu), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam]) if fam != MAU else [p.name for p in _get()[4]]


def all_by_name18():
    """Точки восемнадцати кругов по имени; двойники `exd` точек с `dv` круга 18 — в открытии ворот (не в реестре)."""
    out = {**G17.all_by_name17(), **{p.name: p for p in krug18()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки (S4u, S4ux, S3f, S3x) — поле `bs`; у основ — None."""
    return None if name in BASES.values() else all_by_name18()[name].bs


if __name__ == "__main__":
    g = krug18()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G17.all_by_name17()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU18}
    assert cnt == {"MA": 12, "MB": 4, "MC": 4, "MD": 4}, cnt
    print(len(g), "строк круга 18;", cnt, "справочных MAu:", len(family_nodes(MAU)), "новых с dv:", len(dv_points()), "макс. длина имени:", max(len(p.name) for p in g))
