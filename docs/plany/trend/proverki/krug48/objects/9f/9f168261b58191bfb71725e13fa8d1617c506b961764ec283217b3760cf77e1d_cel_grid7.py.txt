"""Т-004, Л25: сетка круга 7 (CEL_KARTOCHKA.md, «Круг 7», объявлена 05.12.2026 17:40 до счёта и до открытия ворот для пар круга 6) — семейства AD, AE, AF, AG.
Сетку не менять после просмотра результатов. Круги 1–6 не меняются; номера круга 7 — 824 и далее в порядке семейств AD, AE, AF, AG (внутри — по базам / наборам, затем по числу бумаг N).

Базы (названы правилом круга 6): S3 H1 N50 M=N, H1 N100 M=N; S4 H1 p200 m4, H1 p100 m6. Только длинные, пересмотр отбора в первую сессию месяца, веса — доли 1/N, сумма весов ≤ 1.
AD. Ансамбль окон отбора: веса бумаги — среднее весов 1/N по окнам набора E1 {63, 126}, E2 {63, 126, 252}, E3 {21, 63, 126}; N {2, 3, 4}: 4 базы × 3 набора × 3 N = 36.
AE. Ансамбль параметров под отбором (окно 63, N {2, 3, 4}): позиция бумаги — среднее позиций (0 / 1) по наборам параметров. S3: каналы H1 N {25, 50, 100, 200}, M = N (P4) и N {50, 100} (P2);
    S4: H1 p {50, 100, 200} × m {4, 6} (P6) и p {100, 200} × m 4 (P2): 2 стратегии × 2 набора × 3 N = 12.
AF. Состояние рынка (SMA 200 индекса, окно 63, N {2, 3}) на четырёх базах: смена стороны (W круга 5) и деньги в медвежьем состоянии (X круга 5): 4 × 2 × 2 = 16. Четыре точки базы S3 H1 N50 M=N
    (`…+sw200top{2,3}wNu`, `…+cs200top{2,3}wNu`) уже посчитаны в круге 5; перечень карточки (16) исполняется буквально — они пересчитываются как новые точки с суффиксом `+r7`
    (числа обязаны совпасть с кругом 5; соседи K_t — по решётке AF: только по N, поэтому K_t отличается от K_t точки круга 5).
AG. Оба ансамбля сразу: окна E2 и параметры P4 (S3) / P6 (S4), N {2, 3, 4}: 2 × 3 = 6.
Итого 36 + 12 + 16 + 6 = 70 (итог карточки совпадает с перечнем).

Имена: AD — `<основа>+ew{окна}top{N}wNu` (окна через `_`); AE — `S3-H1-ens{P4|P2}-L-f0+lm63top{N}wNu`, `S4-H1-ens{P6|P2}-L-f0+lm63top{N}wNu`; AF — как W, X круга 5 (`+sw200top{N}wNu`, `+cs200top{N}wNu`);
AG — `<AE-основа>+ew63_126_252top{N}wNu`. Соседи для K_t — на один шаг по числу бумаг N внутри семейства, базы (набора окон, набора параметров); AF — как у W, X (по N).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_grid6 as G6  # noqa: E402

FAMILY_RU7 = {"AD": "ансамбль окон отбора", "AE": "ансамбль параметров под отбором (окно 63)", "AF": "состояние рынка (SMA 200 индекса) на новых базах", "AG": "оба ансамбля сразу"}
LM7 = 63
NS7 = (2, 3, 4)
NS_AF = (2, 3)
SMA_AF = 200
WSETS = {"E1": (63, 126), "E2": (63, 126, 252), "E3": (21, 63, 126)}
BASES7 = [("S3", "H1", 50, 1, "f0"), ("S3", "H1", 100, 1, "f0"), ("S4", "H1", 200, 4, "f0"), ("S4", "H1", 100, 6, "f0")]
PSETS = {("S3", "P4"): tuple((n, 1) for n in (25, 50, 100, 200)), ("S3", "P2"): ((50, 1), (100, 1)),
         ("S4", "P6"): tuple((p, m) for p in (50, 100, 200) for m in (4, 6)), ("S4", "P2"): ((100, 4), (200, 4))}
AG_SETS = (("S3", "P4"), ("S4", "P6"))
AG_BASE = {"S3": BASES7[0], "S4": BASES7[3]}                       # одиночная основа, с которой сравнивается ансамбль (AE / AG)
AE_BASE = {("S3", "P4"): BASES7[0], ("S3", "P2"): BASES7[0], ("S4", "P6"): BASES7[3], ("S4", "P2"): BASES7[2]}


def wname(ws):
    return "_".join(map(str, ws))


@dataclass(frozen=True)
class P7(G3.P3):
    """Точка круга 7 (AD, AE, AG; AF — точки `cel_grid5.P5`). ew — окна моментума ансамбля (AD, AG; пусто — одно окно 63); ep — наборы параметров стратегии (a, b) (AE, AG; пусто — параметры
    точки); pset — метка набора параметров (P4, P2, P6); N — `o('top')`. У AE и AG поля a, b — первый набор параметров (справочно: реальные наборы — в `ep`)."""
    ew: tuple = ()
    ep: tuple = ()
    pset: str = ""

    @property
    def wins(self):
        return self.ew or (LM7,)

    @property
    def sets(self):
        return self.ep or ((self.a, self.b),)

    @property
    def params(self):
        x = [G3.P3.params.fget(self), f"отбор: моментум, окна {', '.join(map(str, self.wins))} сес. (веса — среднее 1/N по окнам)" if len(self.wins) > 1 else "отбор: моментум 63 сес."]
        if len(self.sets) > 1:
            x.append(f"ансамбль параметров {self.pset}: " + ", ".join(f"{a}×{b}" if self.strat == "S4" else f"N{a}" for a, b in self.sets) + " (среднее позиций)")
        return "; ".join(x)

    def complexity(self):
        return G3.P3.complexity(self) + int(len(self.wins) > 1) + int(len(self.sets) > 1)


def _p7(spec, name, base, n, **kw):
    strat, tf, a, b, f = spec
    return P7(name=name, strat=strat, fam=kw.pop("fam"), base=base, tf=tf, a=a, b=b, filt=f, opts=G2.opts(top=n, wts="N"), **kw)


def ae_stem(strat, pset):
    return f"{strat}-H1-ens{pset}-L-f0"


def member_names(strat, pset, n):
    """Имена одиночных точек (основы без ансамбля) членов набора параметров под отбором 63 сессии (круги 4 и 6) при числе бумаг n."""
    return [G4.m_name((strat, "H1", a, b, "f0"), LM7, n) for a, b in PSETS[(strat, pset)]]


def build():
    """(точки круга 7 в порядке номеров, соседи {имя: [имена]}); соседи — только внутри решётки семейства, базы (набора) и по числу бумаг."""
    pts, nb = [], {}
    old = set(G6.all_by_name6())

    def add(p, items, co):
        pts.append(p)
        items.append((co, p.name))

    for spec in BASES7:                                                          # AD
        for ek, ws in WSETS.items():
            items = []
            for n in NS7:
                add(_p7(spec, f"{G4.stem(*spec)}+ew{wname(ws)}top{n}wNu", G4.m_name(spec, LM7, n), n, fam="AD", ew=ws), items, (n,))
            G2._link(nb, items, [list(NS7)])
    for (strat, pset), sets in PSETS.items():                                    # AE
        items = []
        for n in NS7:
            sp = AE_BASE[(strat, pset)]
            add(_p7((strat, "H1", *sets[0], "f0"), f"{ae_stem(strat, pset)}+lm63top{n}wNu", G4.m_name(sp, LM7, n), n, fam="AE", ep=sets, pset=pset), items, (n,))
        G2._link(nb, items, [list(NS7)])
    for spec in BASES7:                                                          # AF
        for sel, tag in (("W", "sw"), ("X", "cs")):
            items = []
            for n in NS_AF:
                nm = f"{G4.stem(*spec)}+{tag}{SMA_AF}top{n}wNu"
                nm = nm + "+r7" if nm in old else nm
                add(replace(G5._p5(spec, sel, nm, G4.m_name(spec, LM7, n), n, sm=SMA_AF), fam="AF"), items, (n,))
            G2._link(nb, items, [list(NS_AF)])
    for strat, pset in AG_SETS:                                                  # AG
        items = []
        for n in NS7:
            sets = PSETS[(strat, pset)]
            add(_p7((strat, "H1", *sets[0], "f0"), f"{ae_stem(strat, pset)}+ew{wname(WSETS['E2'])}top{n}wNu", G4.m_name(AG_BASE[strat], LM7, n), n, fam="AG", ew=WSETS["E2"], ep=sets, pset=pset),
                items, (n,))
        G2._link(nb, items, [list(NS7)])
    return pts, nb


_CACHE = {}


def krug7():
    if "pts" not in _CACHE:
        _CACHE["pts"], _CACHE["nb"] = build()
    return _CACHE["pts"]


def neighbours_names(name):
    krug7()
    return list(_CACHE["nb"].get(name, []))


def all_by_name7():
    """Точки семи кругов по имени."""
    return {**G6.all_by_name6(), **{p.name: p for p in krug7()}}


if __name__ == "__main__":
    g = krug7()
    fam = {}
    for p in g:
        fam[p.fam] = fam.get(p.fam, 0) + 1
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G6.all_by_name6()))
    assert fam == {"AD": 36, "AE": 12, "AF": 16, "AG": 6}
    print(len(g), "точек круга 7;", fam)
