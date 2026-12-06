"""Т-005, Л32: сетка круга 10 (CEL_KARTOCHKA.md, «Круг 10», объявлена 06.12.2026 18:20 до счёта) — семейства DA, DB, DC, DE. Сетку не менять после просмотра результатов.
Дивидендное правило T2 = {`dv`, `exd`} (как в круге 9) навешивается на точку-основу кругов 4–8 общим способом: `div_point(src, rule, fam)` — точка круга 9 `P9`, в которой `src` — основа (её состояние
считается на рынке с дивидендами, `cel_run10.wides10`), `r9` — правило; имя `<основа>+dv` / `<основа>+exd`. Правила не копируются: отбор, канал, полоса, фильтры — у основы.
Основы (G8): B3x = S3 H1 N50 M=N; B3y = S3 H1 N100 M=N; B4x = S4 H4 p40 m3; B4y = S4 H1 p200 m4; B4z = S4 H1 p100 m6.
DA. 5 основ × отбор {`lm63` N 2, 3, 4, 6; `dm63a63` N 2, 3, 4; `dm63a126` N 2, 3, 4} × T2 = 100 сочетаний. Соседи — шаг по числу бумаг внутри основы, отбора и правила.
DB. S4 B4x с `atrMmed`, `atrSmed` × `lm63` N {2, 3, 4} × T2 = 12 (соседи — шаг по N); S4 `cf50x1+lm63top3` (B4y) × T2 = 2; S3 `cfyx2+lm63top3` (B3y) × T2 = 2; `sq50+lm63top3` на четырёх
    основах × `exd` = 4 (`dv` — круг 9); у `cf…`, `sq50…` соседей нет (K_k = мера точки). Всего 20.
DC. B3x, B4x × {`lm63top1`, `lm126` N 2, 3} × T2 = 12. Соседи — шаг по N: `lm126` N 2 — 3; у `lm63top1` сосед — `lm63top2` с тем же правилом (узел DA; в обратную сторону связи нет).
DE. 12 точек прежних открытий × T2 = 24 сочетания (список `DE_S4`, `DE_S3`); у DE соседей нет (K_k = мера точки).
Новая точка — та, имени которой нет среди 1154 точек кругов 1–9; сочетание, совпавшее с узлом другого семейства, считается один раз (семейство — первое по порядку DA, DB, DC, DE). Основа, которой нет в реестре
(11 штук: `dm63a63`/`dm63a126` N 2 у B3y и B4y, у B4z — `lm63top6` и шесть точек двойного моментума), считается как «основа без дивидендов» (строка реестра круга 10, семейство прежнего круга 8) — иначе рядом нечего
показать; она вне перечня карточки и в кандидаты не идёт (у неё нет соседей)."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_grid8 as G8  # noqa: E402
import cel_grid9 as G9  # noqa: E402

FAMILY_RU10 = {"DA": "отбор × дивидендное правило", "DB": "иные базы S4 и подтверждение × дивидендное правило", "DC": "край: число бумаг 1, окно 126 × дивидендное правило",
               "DE": "точки прежних открытий с Шарпом ворот выше нуля × дивидендное правило"}
RULES = ("dv", "exd")
BASES10 = [G8.B3X, G8.B3Y, G8.B4X, G8.B4Y, G8.B4Z]
DA_SEL = (("lm63", (2, 3, 4, 6)), ("dm63a63", (2, 3, 4)), ("dm63a126", (2, 3, 4)))
DE_S4 = ["S4-H4-p40-m3-L-f0+dm63a126top2wNu", "S4-H4-p40-m3-L-f0+lm63top1wNu", "S4-Dh-p10-m4-J252", "S4-H1-p200-m4-L-f0+dm63a63top3wNu", "S4-H4-p40-m3-L-f0+lm63top3wNu",
         "S4-H4-p40-m3-L-f0+lm63top2wNu", "S4-H1-p200-m4-L-f0+sq50+lm63top3wNu", "S4-H1-p200-m4-L-f0+cf50x1+lm63top3wNu"]
DE_S3 = ["S3-H1-N100-MN-L-f0+sq50+lm63top3wNu", "S3-H1-N100-MN-L-f0+cfyx2+lm63top3wNu", "S3-H1-N50-MN-L-f0+sw200top3wNu", "S3-H1-N50-MN-L-f0+lm63top3wNu"]
S3_PAIR = "S3-H1-N50-MN-L-f0+lm63top3wNu+exd"        # S3 лучшей пары всех открытий (открытие 29): партнёр всех пар DE


def div_point(src, rule, fam):
    """Точка круга 10: основа src (точка кругов 4–8 или основа без дивидендов) + правило rule (`dv` | `exd`). Поля основы (отбор, веса, таймфрейм) копируются; состояние — по основе."""
    desc = f"{src.params}; {G9.RU[rule]}"
    return G9._copy(src, name=f"{src.name}+{rule}", fam=fam, base=src.name, src=src.name, dv="dv" if rule == "dv" else "dvs", r9=rule, desc=desc, cx=src.complexity() + 1)


def lm_src(spec, lm, n, old, supp):
    """Основа с отбором N сильнейших за lm сессий (имя — `G4.m_name`); нет в реестре — строится как в BA круга 8 (фиксируется в `supp`)."""
    nm = G4.m_name(spec, lm, n)
    if nm in old:
        return old[nm]
    return supp.setdefault(nm, replace(G4._pt(spec, "M", n, nm, G4.stem(*spec), lm), fam="BA"))


def dm_src(spec, la, n, old, supp):
    """Основа «двойной моментум» (N сильнейших за 63 сессии, абсолютный фильтр за la): как в BB круга 8."""
    nm = f"{G4.stem(*spec)}+dm63a{la}top{n}wNu"
    if nm in old:
        return old[nm]
    return supp.setdefault(nm, replace(G5._p5(spec, "V", nm, G8.sel_name(spec, n), n, la=la), fam="BB"))


def build():
    """(точки круга 10 в порядке номеров: сначала с дивидендами (DA, DB, DC, DE), затем основы без дивидендов; соседи {имя: [имена]}; узлы {семейство: [имена]}; основы без дивидендов {имя: точка})."""
    old, have = G8.all_by_name8(), set(G9.all_by_name9())
    nb, nodes, pts, supp = {}, {f: [] for f in FAMILY_RU10}, {}, {}

    def add(fam, src, rule):
        p = div_point(src, rule, fam)
        nodes[fam].append(p.name)
        if p.name not in have:
            pts.setdefault(p.name, p)
        return p.name

    for rule in RULES:                                                                   # DA
        for spec in BASES10:
            for sel, ns in DA_SEL:
                items = [((n,), add("DA", lm_src(spec, 63, n, old, supp) if sel == "lm63" else dm_src(spec, int(sel[5:]), n, old, supp), rule)) for n in ns]
                G2._link(nb, items, [list(ns)])
    b4x, b4y, b3y = G8.B4X, G8.B4Y, G8.B3Y                                               # DB
    for rule in RULES:
        for combo in ("atrMmed", "atrSmed"):
            items = [((n,), add("DB", old[f"{G4.stem(*b4x)}+{combo}+lm63top{n}wNu"], rule)) for n in G8.NS_C]
            G2._link(nb, items, [list(G8.NS_C)])
        add("DB", old[f"{G4.stem(*b4y)}+cf50x1+lm63top3wNu"], rule)
        add("DB", old[f"{G4.stem(*b3y)}+cfyx2+lm63top3wNu"], rule)
    for spec in BASES10[:4]:
        add("DB", old[f"{G4.stem(*spec)}+sq50+lm63top3wNu"], "exd")
    for spec in (G8.B3X, b4x):                                                           # DC
        for rule in RULES:
            one = add("DC", old[G4.m_name(spec, 63, 1)], rule)
            two = [((n,), add("DC", old[G4.m_name(spec, 126, n)], rule)) for n in (2, 3)]
            G2._link(nb, two, [[2, 3]])
            nb.setdefault(one, []).append(f"{G4.m_name(spec, 63, 2)}+{rule}")            # шаг по N: lm63top2 — узел DA (в обратную сторону связи нет)
    for name in DE_S4 + DE_S3:                                                           # DE
        for rule in RULES:
            add("DE", old[name], rule)
    return list(pts.values()) + list(supp.values()), nb, nodes, supp


_CACHE = {}


def krug10():
    if "pts" not in _CACHE:
        _CACHE["pts"], _CACHE["nb"], _CACHE["nodes"], _CACHE["supp"] = build()
    return _CACHE["pts"]


def neighbours_names(name):
    """Соседи точки круга 10 (по решётке её семейства); у точки без соседей и у чужой точки — пусто."""
    krug10()
    return list(_CACHE["nb"].get(name, []))


def family_nodes(fam):
    """Имена всех узлов семейства (новых и уже посчитанных в кругах 1–9), по перечню карточки."""
    krug10()
    return list(_CACHE["nodes"][fam])


def support_names():
    """Основы без дивидендов, добавленные в круг 10 (нет в реестре кругов 1–9)."""
    krug10()
    return list(_CACHE["supp"])


def all_by_name10():
    """Точки десяти кругов по имени."""
    return {**G9.all_by_name9(), **{p.name: p for p in krug10()}}


if __name__ == "__main__":
    g = krug10()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G9.all_by_name9()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU10}
    assert cnt == {"DA": 100, "DB": 20, "DC": 12, "DE": 24}, cnt
    new = {f: sum(1 for p in g if p.name in set(family_nodes(f)) and isinstance(p, G9.P9)) for f in FAMILY_RU10}
    print(len(g), "строк круга 10;", cnt, "новых по семействам (по первому вхождению не разделено):", new, "основ без дивидендов:", len(support_names()))
