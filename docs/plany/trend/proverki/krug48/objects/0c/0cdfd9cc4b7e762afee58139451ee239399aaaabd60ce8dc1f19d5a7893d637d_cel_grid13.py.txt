"""Т-009, Л41: сетка круга 13 (CEL_KARTOCHKA.md, «Т-009 … круг 13», объявлена 07.12.2026 до счёта) — семейства GA, GB, GC, GD, GE; все точки с `dv`; 13 + 18 + 9 + 14 + 7 = 61 сочетание. Сетку не менять после просмотра.
S3f = `S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv` (закреплённая); S4 — основа B4x = H4 p40 m3, отбор трёх бумаг, веса 1/3 на место. Основа без дивидендов — имя без `+dv`, семейство `<GA>0` (для таблиц «рядом»;
в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот).
Имя: S3 `S3-H1-N50-M{M|N}-L-f0[+nt{T}g{g}|+cfH4p40m3x{1|2}|+be{G}|+mf{L}e|+mf{L}e50]+dm63a63top3wNu+dv`; S4 `<основа>[+mf{L}e|+mf{L}e50[u]][+mxST{p}{e|e50}|+br{Q}{e|e50}][+py{G}]+<ранг>top3wNu+dv`,
ранг — `lm63` (месяц), `lm63wk` (неделя), `lm21`, `lm126`, `lm252s21`, `rm63`, `hi252`, `dm63a63`. GB — точки круга 12 (`cel_grid12.make12`, правила `cel_sel12`); остальные — `P13` (правила `cel_sel13`).
Соседи для K: GA — M 25 — 35 — 50 (S3f), T 10 — 20 при том же g, L 100 — 200 (`mf100e`, `mf200e`), G 5 — 10, у остальных K_k = мера точки; GB — шаг по p на H4 при m3 (20 — 40 — 80), по m на H4 при p40 (3 — 4 — 5),
на D — m3 и m4, на H1 — две точки друг для друга (при одном фильтре); GC — p 10 — 20, Q 35 — 50 (при одном режиме), у `mf100e+br50` — мера точки; GD — пара с другим режимом фильтра при том же ранге;
GE — шаг по L (`mfLe50u`), по L и по G (`pyG`)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid8 as G8  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid12 as G12  # noqa: E402

FAMILY_RU13 = {"GA": "S3: более ранний выход, выход по времени, защита безубытка, фильтры, подтверждение полосой", "GB": "S4: полосы под фильтром на вход",
               "GC": "S4: фильтр по Supertrend индекса и по ширине рынка", "GD": "S4: другое ранжирование бумаг", "GE": "S4: неполный вход с доращиванием"}
S3_FIXED = G11.S3_FIXED
B3X, B4X, B4Y, B4Z = G8.B3X, G8.B4X, G8.B4Y, G8.B4Z
REF13 = ("S4-H4-p40-m3-L-f0+mf100e+lm63top3wNu+dv", "S4-H4-p40-m3-L-f0+mf100e50+lm63top3wNu+dv")     # основы сравнения: открытия 48 и 55
S4_OPEN55 = REF13[1]
BANDS = [("S4", "H4", 20, 3, "f0"), ("S4", "H4", 40, 3, "f0"), ("S4", "H4", 80, 3, "f0"), ("S4", "H4", 40, 4, "f0"), ("S4", "H4", 40, 5, "f0"), ("S4", "D", 10, 3, "f0"), ("S4", "D", 10, 4, "f0"), B4Y, B4Z]
RANKS = ("lm21", "lm126", "lm252s21", "rm63", "hi252", "dm63a63", "lm63wk")
RANK_RU = {"lm21": "доходность за 21 сессию", "lm126": "доходность за 126 сессий", "lm252s21": "доходность за 252 сессии без последних 21", "rm63": "доходность за 63 сессии / std дневных доходностей тех же сессий",
           "hi252": "закрытие / максимум закрытий за 252 сессии", "dm63a63": "двойной моментум: 63 сессии, проходит при доходности за 63 сессии выше накопленной ставки",
           "lm63wk": "доходность за 63 сессии, пересмотр в первую сессию недели", "lm63": "доходность за 63 сессии"}


@dataclass(frozen=True)
class P13(G12.P12):
    """Точка круга 13. fl — дополнительные флаги рынка ((`st`, p) | (`br`, Q)), fm — режим (`e` — на вход, `e50` — вход с весом × 0,5); ge — доращивание (('u',) — `mfLe50u`, ('py', G)); rk — ранжирование;
    la — окно абсолютного фильтра (`dm63a63`); be — защита безубытка G (S3). S3: mx — явное M, nt — выход по времени (T, g), cf — подтверждающая полоса (ТФ, p, m), xit — выход x1 | x2."""
    fl: tuple = ()
    fm: str = ""
    ge: tuple = ()
    rk: str = "lm63"
    la: int = 0
    be: float = 0.0


def pct(x):
    return f"{round(100 * x)}"


def rule_of(strat, mf, e5, fl, fm, ge, nt, cf, xit, be):
    """(часть имени, описание правила)."""
    nm, ds = "", []
    if nt:
        nm, ds = nm + f"+nt{nt[0]}g{pct(nt[1])}", ds + [f"выход по времени: через {nt[0]} сес. закрытие не выше входа × (1 + {pct(nt[1])} %)"]
    if cf:
        nm, ds = nm + f"+cf{cf[0]}p{cf[1]}m{cf[2]}x{xit}", ds + [f"вход при Supertrend {cf[0]} p={cf[1]} m={cf[2]} вверх; выход " + ("по каналу" if xit == 1 else "по каналу либо при повороте полосы вниз")]
    if be:
        nm, ds = nm + f"+be{pct(be)}", ds + [f"защита безубытка: после закрытия не ниже входа × (1 + {pct(be)} %) выход при закрытии не выше входа"]
    if mf:
        nm, ds = nm + f"+mf{mf[0]}{mf[1]}", ds + [f"фильтр на вход: IMOEX прошлой сессии выше SMA {mf[0]}"]
    if e5:
        nm, ds = nm + f"+mf{e5[0]}e50" + ("u" if ge == ("u",) else ""), ds + [f"неполный вход: IMOEX ниже SMA {e5[0]} — вход с весом × {e5[1]}" + ("; вес доводится до полного при возврате индекса выше средней" if ge == ("u",) else "")]
    for kind, x in fl:
        tag = f"mxST{x}" if kind == "st" else f"br{x}"
        nm, ds = nm + f"+{tag}{fm}", ds + [(f"Supertrend IMOEX p={x} m=3 вверх" if kind == "st" else f"доля бумаг в длинном состоянии не меньше {x} %") + (" — фильтр на вход" if fm == "e" else " — иначе вход с весом × 0,5")]
    if ge and ge[0] == "py":
        nm, ds = nm + f"+py{pct(ge[1])}", ds + [f"любой вход с весом × 0,5; полный вес после закрытия не ниже входа × (1 + {pct(ge[1])} %)"]
    return nm, ds


def make13(spec, fam, mf=(), e5=(), fl=(), fm="", ge=(), rk="lm63", nt=(), cf=(), xit=0, be=0.0, mx=0, dv="dv"):
    """P13 (dv = '' — основа без дивидендов, семейство `<fam>0`)."""
    strat, tf, a, b, f = spec
    stem = G4.stem(*spec) if not mx else f"S3-{tf}-N{a}-M{mx}-L-{f}"
    rule, ds = rule_of(strat, mf, e5, fl, fm, ge, nt, cf, xit, be)
    sel = f"dm63a63top3wNu" if strat == "S3" else f"{rk}top3wNu"
    rk = "dm63a63" if strat == "S3" else rk
    nm = f"{stem}{rule}+{sel}"
    parts = ([f"N={a}; M={mx or (a if b == 1 else a // 2)}"] if strat == "S3" else [f"p={a}; m={b}"]) + ds + [f"отбор: топ-3, {RANK_RU[rk]}", "веса 1/N"] + (["дивиденд после налога зачислен (dv)"] if dv else [])
    return P13(name=nm + ("+dv" if dv else ""), strat=strat, fam=fam if dv else fam + "0", base=nm if dv else stem, tf=tf, a=a, b=b, filt="f0", dh=tf == "D", opts=G2.opts(top=3, wts="N"), mx=mx,
               lm=63, sel="M", per="W" if rk == "lm63wk" else "M", src=nm if dv else "", dv=dv, r9="dv" if dv else "", desc="; ".join(parts), cx=2 + len(ds), mf=mf, nt=nt, cf=cf, xit=xit, e5=e5,
               wm="Nu", fl=fl, fm=fm, ge=ge, rk="lm63" if rk == "lm63wk" else rk, la=63 if rk == "dm63a63" else 0, be=be, rule=rule)


def to_base13(p):
    """Та же точка без дивидендов (семейство `<fam>0`, основа — стебель без правил)."""
    stem = G4.stem(p.strat, p.tf, p.a, p.b, "f0") if not p.mx else f"S3-{p.tf}-N{p.a}-M{p.mx}-L-f0"
    return replace(p, name=p.name[:-3], fam=p.fam + "0", base=stem, src="", dv="", r9="", desc=p.desc.replace("; дивиденд после налога зачислен (dv)", ""))


def chain(nb, names):
    """Соседи по порядку в цепочке names (шаг на один узел)."""
    G2._link(nb, [((i,), n) for i, n in enumerate(names)], [list(range(len(names)))])


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    have = set(G12.all_by_name12())
    nodes, nb, new = {f: [] for f in FAMILY_RU13}, {}, {}

    def add(p):
        nodes[p.fam].append(p.name)
        if p.name not in have:
            new.setdefault(p.name, p)
        return p.name

    m25, m35 = add(make13(B3X, "GA", mx=25)), add(make13(B3X, "GA", mx=35))                                 # GA
    chain(nb, [m25, m35, S3_FIXED])
    nts = {(t, g): add(make13(B3X, "GA", nt=(t, g))) for t in (10, 20) for g in (0.0, 0.03)}
    for g in (0.0, 0.03):
        chain(nb, [nts[(10, g)], nts[(20, g)]])
    chain(nb, [add(make13(B3X, "GA", mf=(100, "e"))), add(make13(B3X, "GA", mf=(200, "e")))])
    add(make13(B3X, "GA", e5=(100, 0.5)))
    for x in (1, 2):
        add(make13(B3X, "GA", cf=("H4", 40, 3), xit=x))
    chain(nb, [add(make13(B3X, "GA", be=0.05)), add(make13(B3X, "GA", be=0.10))])
    for flt in ({"mf": (100, "e")}, {"e5": (100, 0.5)}):                                                    # GB
        pts = {s: add(replace(G12.make12(s, "GB", **flt), dh=s[1] == "D")) for s in BANDS}
        chain(nb, [pts[BANDS[0]], pts[BANDS[1]], pts[BANDS[2]]])
        chain(nb, [pts[BANDS[1]], pts[BANDS[3]], pts[BANDS[4]]])
        chain(nb, [pts[BANDS[5]], pts[BANDS[6]]])
        chain(nb, [pts[BANDS[7]], pts[BANDS[8]]])
    for mode in ("e", "e50"):                                                                               # GC
        chain(nb, [add(make13(B4X, "GC", fl=(("st", p),), fm=mode)) for p in (10, 20)])
    for mode in ("e", "e50"):
        chain(nb, [add(make13(B4X, "GC", fl=(("br", q),), fm=mode)) for q in (35, 50)])
    add(make13(B4X, "GC", mf=(100, "e"), fl=(("br", 50),), fm="e"))
    for rk in RANKS:                                                                                        # GD
        pair = [add(make13(B4X, "GD", rk=rk, **flt)) for flt in ({"mf": (100, "e")}, {"e5": (100, 0.5)})]
        chain(nb, pair)
    chain(nb, [add(make13(B4X, "GE", e5=(length, 0.5), ge=("u",))) for length in (50, 100, 200)])          # GE
    items = [((length, g), add(make13(B4X, "GE", mf=(length, "e"), ge=("py", g)))) for length in (100, 200) for g in (0.05, 0.10)]
    G2._link(nb, items, [[100, 200], [0.05, 0.10]])
    pts = list(new.values())
    bases = {}
    for p in pts:
        q = to_base13(p) if isinstance(p, P13) else G12.to_base(p)
        if q.name not in have:
            bases.setdefault(q.name, q)
    return pts, list(bases.values()), nb, nodes


_CACHE = {}


def _get():
    if "b" not in _CACHE:
        _CACHE["b"] = build()
    return _CACHE["b"]


def krug13():
    """Строки круга 13 по номерам: новые точки с `dv`, затем основы без дивидендов."""
    new, bases, _, _ = _get()
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name13():
    """Точки тринадцати кругов по имени; двойники `exd` точек с `dv` круга 13 — в открытии ворот (не в реестре)."""
    out = {**G12.all_by_name12(), **{p.name: p for p in krug13()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


if __name__ == "__main__":
    g = krug13()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G12.all_by_name12()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU13}
    assert cnt == {"GA": 13, "GB": 18, "GC": 9, "GD": 14, "GE": 7}, cnt
    print(len(g), "строк круга 13;", cnt, "новых с dv:", len(dv_points()))
