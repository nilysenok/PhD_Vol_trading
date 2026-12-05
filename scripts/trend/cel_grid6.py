"""Т-004, Л24: сетка круга 6 (CEL_KARTOCHKA.md, «Круг 6», объявлена 05.12.2026 17:20 до счёта и до открытия ворот для пар круга 5) — семейства AA, AB, AC.
Сетку не менять после просмотра результатов. Круги 1–5 не меняются; номера круга 6 — 713 и далее в порядке семейств AA, AB, AC (внутри — по ТФ, затем по осям, как в списках ниже).

Отбор у всех точек: N сильнейших за 63 сессии, пересмотр в первую сессию месяца, веса 1/N, только длинные (как M круга 4 с Lm = 63).
AA. S4 под отбором: H4 p {20, 40, 80} × m {2, 3, 4, 5}; H1 p {50, 100, 200} × m {4, 6, 8}; × N {2, 3, 4}. Точки (H4 40 × 3) и (H1 50 × 6) — круг 4 (`…+lm63top{N}wNu`), в круг 6 не входят,
    но стоят в решётке узлами: новых 11 × 3 + 8 × 3 = 57.
AB. S3 под отбором: H1 N {25, 50, 100, 200} × M {N, N/2}; H4 N {20, 40, 80} × M {N, N/2}; × N {2, 3, 4}. Узлы круга 4 — (H1 N50 M=N) и (H1 N100 M=N/2): новых 6 × 3 + 6 × 3 = 36.
AC. Вход на часовых по дневным уровням (семейство F круга 2, без фильтра) под отбором: S4 F p10 × m {3, 4} × N {2, 3, 4} (6); S3 F N {20, 40} × M {N, N/2} × N {2, 3, 4} (12).
Итого 57 + 36 + 18 = 111 точек (итог карточки совпадает с перечнем).

Имена: `<основа>+lm63top{N}wNu`; основа AA, AB — как в круге 1 (`S4-H4-p20-m2-L-f0`, `S3-H4-N20-MN2-L-f0`), AC — как в круге 2 (`S4-F-p10-m3-L-f0`, `S3-F-N20-MN-L-f0`).
Соседи для K_t — на один шаг по числовому параметру внутри решётки (ТФ и тип выхода M фиксированы): AA — по p, по m и по N (числу бумаг {2, 3, 4}); AB — по N канала (M масштабируется:
тип M = N / N/2 остаётся) и по числу бумаг; AC — по m (S4) или N канала (S3) и по числу бумаг. Соседи — только внутри своей решётки (одно семейство основ, один ТФ).
«Внутренняя» точка: у каждого числового параметра стратегии есть сосед с обеих сторон решётки, и число бумаг N = 3 (у AC по m и по N канала только два значения — внутренних точек нет).
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid5 as G5  # noqa: E402

FAMILY_RU6 = {"AA": "S4 под отбором: p × m × число бумаг", "AB": "S3 под отбором: N канала × M × число бумаг", "AC": "вход на часовых по дневным уровням (F) под отбором"}
LM6 = 63
NS6 = (2, 3, 4)
S4_AXES = {"H4": ((20, 40, 80), (2, 3, 4, 5)), "H1": ((50, 100, 200), (4, 6, 8))}
S3_AXES = {"H1": (25, 50, 100, 200), "H4": (20, 40, 80)}
F_S4_M, F_S3_N = (3, 4), (20, 40)
EXISTING4 = {G4.m_name(("S4", "H4", 40, 3, "f0"), LM6, n) for n in NS6} | {G4.m_name(("S4", "H1", 50, 6, "f0"), LM6, n) for n in NS6} \
    | {G4.m_name(("S3", "H1", 50, 1, "f0"), LM6, n) for n in NS6} | {G4.m_name(("S3", "H1", 100, 2, "f0"), LM6, n) for n in NS6}


def _lattice(nb, inner, items, orders):
    """Соседи (`cel_grid2._link`) и признак «внутренняя»: у каждой числовой оси координата не на краю её порядка (ось с None — не числовая, не считается)."""
    G2._link(nb, items, orders)
    for co, nm in items:
        inner[nm] = all(0 < o.index(co[ax]) < len(o) - 1 for ax, o in enumerate(orders) if o is not None)


def _mk(spec, fam, n, name, base, f_kind=False):
    pt = replace(G4._pt(spec, "M", n, name, base, LM6), fam=fam)
    return replace(pt, kind="mtf") if f_kind else pt


def build():
    """(новые точки круга 6 в порядке номеров, соседи {имя: [имена]}, {имя: внутренняя}); решётка включает узлы круга 4 (в список точек они не входят)."""
    pts, nb, inner = [], {}, {}

    def node(spec, fam, n, name=None, base=None, f_kind=False):
        nm = name or G4.m_name(spec, LM6, n)
        if nm not in EXISTING4:
            pts.append(_mk(spec, fam, n, nm, base or G4.stem(*spec), f_kind))
        return nm

    for tf, (ps, ms) in S4_AXES.items():                                         # AA
        items = [((p, m, n), node(("S4", tf, p, m, "f0"), "AA", n)) for p in ps for m in ms for n in NS6]
        _lattice(nb, inner, items, [list(ps), list(ms), list(NS6)])
    for tf, ns in S3_AXES.items():                                               # AB
        items = [((b, a, n), node(("S3", tf, a, b, "f0"), "AB", n)) for a in ns for b in (1, 2) for n in NS6]
        _lattice(nb, inner, items, [None, list(ns), list(NS6)])
    items = []                                                                   # AC: S4
    for m in F_S4_M:
        for n in NS6:
            st = f"S4-F-p10-m{m}-L-f0"
            items.append(((m, n), node(("S4", "H1", 10, m, "f0"), "AC", n, f"{st}+lm63top{n}wNu", st, True)))
    _lattice(nb, inner, items, [list(F_S4_M), list(NS6)])
    items = []                                                                   # AC: S3
    for a in F_S3_N:
        for b in (1, 2):
            for n in NS6:
                st = f"S3-F-N{a}-M{'N' if b == 1 else 'N2'}-L-f0"
                items.append(((b, a, n), node(("S3", "H1", a, b, "f0"), "AC", n, f"{st}+lm63top{n}wNu", st, True)))
    _lattice(nb, inner, items, [None, list(F_S3_N), list(NS6)])
    return pts, nb, inner


_CACHE = {}


def krug6():
    if "pts" not in _CACHE:
        _CACHE["pts"], _CACHE["nb"], _CACHE["inner"] = build()
    return _CACHE["pts"]


def neighbours_names(name):
    krug6()
    return list(_CACHE["nb"].get(name, []))


def is_inner(name):
    """Внутренняя точка решётки круга 6 (узлы круга 4 тоже имеют признак, но в контраст (а) круга 6 не идут: он называется среди точек круга 6)."""
    krug6()
    return bool(_CACHE["inner"].get(name, False))


def all_by_name6():
    """Точки шести кругов по имени."""
    return {**G5.all_by_name5(), **{p.name: p for p in krug6()}}


if __name__ == "__main__":
    g = krug6()
    fam = {}
    for p in g:
        fam[p.fam] = fam.get(p.fam, 0) + 1
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G5.all_by_name5()))
    assert fam == {"AA": 57, "AB": 36, "AC": 18} and EXISTING4 <= set(G4.all_by_name4())
    print(len(g), "точек круга 6;", fam, "; внутренних:", sum(is_inner(p.name) for p in g))
