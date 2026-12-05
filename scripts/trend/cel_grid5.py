"""Т-004, Л23: сетка круга 5 (CEL_KARTOCHKA.md, «Круг 5», объявлена 05.12.2026 17:00 до счёта и до открытия ворот для пар круга 4) — семейства U, V, W, X, Y.
Сетку не менять после просмотра результатов. Круги 1–4 не меняются; номера круга 5 — 651 и далее в порядке семейств (внутри — по базам, затем по осям, как в списках ниже).

Перечень карточки даёт 62 точки (итог карточки совпадает): U 14 (Lm {21, 42, 63} × N {1, 2, 3} = 9 на базу, из них (63; 2) и (63; 3) — точки круга 4: 7 новых на базу), V 18 (2 × N {2, 3, 4} ×
La {63, 126, 252}), W 12 (2 × S {100, 200} × N {2, 3, 4}), X 12 (то же), Y 6 (2 × N {2, 3, 4}). Базы: S3 H1 N50 M=N; S4 H4 p40 m3 f0. Веса 1/N; отбор в первую сессию месяца (Y — недели)
по данным до прошлой сессии.

Имена: U — `<база>+lm{Lm}top{N}wNu` (как M круга 4: точки (63; 2), (63; 3) — круг 4); V — `+dm63a{La}top{N}wNu`; W — `+sw{S}top{N}wNu` (смена стороны); X — `+cs{S}top{N}wNu` (деньги);
Y — `+wk63top{N}wNu`.
Соседи для K — на один шаг по числовому параметру внутри семейства и базы: U — по Lm {21, 42, 63} и по N {1, 2, 3, 4} (узел (63; 4) — точка круга 4 `…+lm63top4wNu`, она с (63; 2) и (63; 3)
стоит в семействе U соседом); V — по N {2, 3, 4} и La {63, 126, 252}; W, X — по N {2, 3, 4} и S {100, 200}; Y — по N {2, 3, 4}.
База для таблиц: U — точка базы без отбора; V, W, X, Y — точка круга 4 `…+lm63top{N}wNu` той же базы и того же N.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402

FAMILY_RU5 = {"U": "край окна и числа бумаг (N = 1…3, окно 21–63)", "V": "двойной моментум с коротким окном 63", "W": "смена стороны по состоянию рынка (короткие по слабейшим)",
              "X": "то же, но в медвежьем состоянии — деньги", "Y": "недельный пересмотр отбора, окно 63"}
BASES5 = [G4.BASES[0], G4.BASES[2]]                      # S3 H1 N50 M=N f0; S4 H4 p40 m3 f0
LMS5, NS_U, N_U_AX = (21, 42, 63), (1, 2, 3), (1, 2, 3, 4)
LM_REL = 63                                              # окно относительного моментума V, W, X, Y
NS5, LAS, SMAS = (2, 3, 4), (63, 126, 252), (100, 200)
SEL_RU5 = {"V": "отбор: моментум 63 сес.; берётся, если доходность за {la} сес. выше накопленной ставки (иначе доля в деньгах)",
           "W": "отбор: моментум 63 сес.; индекс (закрытие прошлого дня) выше SMA {sm} — длинные по N сильнейшим, ниже — короткие по N слабейшим",
           "X": "отбор: моментум 63 сес.; индекс (закрытие прошлого дня) выше SMA {sm} — длинные по N сильнейшим, ниже — деньги"}


@dataclass(frozen=True)
class P5(G3.P3):
    """Точка круга 5 с правилом V, W или X (U и Y — точки `cel_grid4.P4` с семейством U, Y). sel — V, W, X; la — окно абсолютного моментума (V); sm — SMA индекса (W, X); N — `o('top')`.
    W — длинные и короткие (shorts); X — только длинные, но в медвежьем состоянии рынка вне рынка."""
    sel: str = "V"
    la: int = 0
    sm: int = 0

    @property
    def params(self):
        return G3.P3.params.fget(self) + "; " + SEL_RU5[self.sel].format(la=self.la, sm=self.sm)

    def complexity(self):
        return G3.P3.complexity(self) + 1


def stem(spec):
    return G4.stem(*spec)


def _p5(spec, sel, name, base, n, **kw):
    strat, tf, a, b, f = spec
    return P5(name=name, strat=strat, fam=sel, base=base, tf=tf, a=a, b=b, filt=f, opts=G2.opts(top=n, wts="N"), shorts=sel == "W", sel=sel, **kw)


def build():
    """(точки круга 5 в порядке номеров, соседи {имя: [имена]}); соседи есть и у точек круга 4 (узлы U), K считается только для точек круга 5."""
    pts, nb = [], {}
    old4 = {p.name for p in G4.krug4()}
    for spec in BASES5:                                                        # U
        items = []
        for lm in LMS5:
            for n in NS_U:
                nm = G4.m_name(spec, lm, n)
                if nm not in old4:
                    pts.append(replace(G4._pt(spec, "M", n, nm, stem(spec), lm), fam="U"))
                items.append(((lm, n), nm))
        items.append(((63, 4), G4.m_name(spec, 63, 4)))
        G2._link(nb, items, [list(LMS5), list(N_U_AX)])
    for spec in BASES5:                                                        # V
        items = []
        for n in NS5:
            for la in LAS:
                nm = f"{stem(spec)}+dm63a{la}top{n}wNu"
                pts.append(_p5(spec, "V", nm, G4.m_name(spec, LM_REL, n), n, la=la))
                items.append(((n, la), nm))
        G2._link(nb, items, [list(NS5), list(LAS)])
    for sel, tag in (("W", "sw"), ("X", "cs")):                                # W, X
        for spec in BASES5:
            items = []
            for s in SMAS:
                for n in NS5:
                    nm = f"{stem(spec)}+{tag}{s}top{n}wNu"
                    pts.append(_p5(spec, sel, nm, G4.m_name(spec, LM_REL, n), n, sm=s))
                    items.append(((s, n), nm))
            G2._link(nb, items, [list(SMAS), list(NS5)])
    for spec in BASES5:                                                        # Y
        items = []
        for n in NS5:
            nm = f"{stem(spec)}+wk63top{n}wNu"
            pts.append(replace(G4._pt(spec, "Q", n, nm, G4.m_name(spec, LM_REL, n), LM_REL, "W"), fam="Y"))
            items.append(((n,), nm))
        G2._link(nb, items, [list(NS5)])
    return pts, nb


_CACHE = {}


def krug5():
    if "pts" not in _CACHE:
        _CACHE["pts"], _CACHE["nb"] = build()
    return _CACHE["pts"]


def neighbours_names(name):
    krug5()
    return list(_CACHE["nb"].get(name, []))


def all_by_name5():
    """Точки пяти кругов по имени."""
    return {**G4.all_by_name4(), **{p.name: p for p in krug5()}}


if __name__ == "__main__":
    g = krug5()
    fam = {}
    for p in g:
        fam[p.fam] = fam.get(p.fam, 0) + 1
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G4.all_by_name4()))
    print(len(g), "точек круга 5;", fam)
