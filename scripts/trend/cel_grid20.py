"""Т-009, Л50: сетка круга 20 (CEL_KARTOCHKA.md, «Круг 20 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства PA–PC; все точки с `dv`; 4 + 6 + 4 = 14 сочетаний. Сетку не менять после просмотра.
Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S3x = `S3-H1-N50-MN-L-f0+xd+dm63a63top3wNu+dv`. Основа без дивидендов — имя без `+dv`, семейство `<PA>0` (для таблиц «рядом»; в кандидаты
не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот). Ранг считает `cel_sel20` (P20); условие абсолютного моментума — как у основы (`a63`: доходность за 63 сессии выше накопленной ставки).
PA (Г34): `fdW` — доля сессий с ростом закрытия минус доля сессий с падением за W сессий; W {63; 126} × {S4u; S3x} = 4. Соседи — W 63 и 126 при той же основе.
PB (Г35): `crW` — среднее перцентильных мест обычного моментума (63 сессии) и остаточного `rbW`, W {63; 126}; `cf63` — среднее мест обычного моментума и `fd63`; × {S4u; S3x} = 6. Соседи: `cr63` и `cr126`; `cf63` — нет.
PC (Г36): `erW` — |закрытие сейчас − закрытие W сессий назад| / сумма модулей дневных изменений закрытия за W сессий; W {63; 126} × {S4u; S3x} = 4. Соседи — W 63 и 126.
Имя точки — основа с заменой `dm63` на код ранга: `…+fd63a63top3wNu+dv`."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid14 as G14  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid18 as G18  # noqa: E402
import cel_grid19 as G19  # noqa: E402

FAMILY_RU20 = {"PA": "ранг по непрерывности тренда (fdW)", "PB": "составной ранг (crW, cf63)", "PC": "ранг по прямолинейности движения (erW)"}
S4U, S4UX, S3F, S3X, BASES = G19.S4U, G19.S4UX, G19.S3F, G19.S3X, G19.BASES
BASES20, WINDOWS = (S4U, S3X), (63, 126)
RANK_RU = {
    "fd": "ранг — доля сессий с ростом закрытия минус доля сессий с падением за {w} сес.",
    "cr": "ранг — среднее перцентильных мест доходности за 63 сес. и остаточного моментума за {w} сес. (бета — за 126 сес.)",
    "cf": "ранг — среднее перцентильных мест доходности за 63 сес. и доли растущих минус падающих сессий за {w} сес.",
    "er": "ранг — |закрытие сейчас − закрытие {w} сес. назад| / сумма модулей дневных изменений закрытия за {w} сес.",
}


@dataclass(frozen=True)
class P20(G19.P19):
    """Точка круга 20: точка круга 15–19 (основа `bs`) с рангом отбора `rn` (код: fd63 | fd126 | cr63 | cr126 | cf63 | er63 | er126)."""
    rn: str = ""


def to20(p, **kw):
    """P20 из точки P19 / P18 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G19.P19) if hasattr(p, f.name)}
    d.update(kw)
    return P20(**d)


def make_rank(base, code):
    """Точка основы `base` (S4u | S3x) с рангом `code` вместо `dm63` (условие `a63` и три места — как у основы); имя `…+{code}a63top3wNu+dv`."""
    p = G19.to19(G16.base_point(base), bs=base)
    nm = p.name[:-3].replace("+dm63a63", f"+{code}a63")
    assert nm != p.name[:-3], base
    d = p.desc.replace("ранг — доходность за 63 сес.", RANK_RU[code[:2]].format(w=code[2:]))
    return to20(p, name=nm + "+dv", fam=FAMILY_OF[code[:2]], base=nm, src=nm, desc=d, cx=p.cx + 1, bs=base, rk=code, rn=code)


FAMILY_OF = {"fd": "PA", "cr": "PB", "cf": "PB", "er": "PC"}


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, nb, new = {f: [] for f in FAMILY_RU20}, {}, {}

    def add(code, base):
        p = make_rank(base, code)
        nodes[p.fam].append(p.name)
        new.setdefault(p.name, p)
        return p.name

    for b in BASES20:                                                                                         # PA: W 63 и 126
        G14.link(nb, [add(f"fd{w}", b) for w in WINDOWS])
    for b in BASES20:                                                                                         # PB: cr63 — cr126; cf63 без соседей
        G14.link(nb, [add(f"cr{w}", b) for w in WINDOWS])
        add("cf63", b)
    for b in BASES20:                                                                                         # PC: W 63 и 126
        G14.link(nb, [add(f"er{w}", b) for w in WINDOWS])
    pts = list(new.values())
    bases = {}
    for p in pts:
        q = G13.to_base13(p)
        bases.setdefault(q.name, q)
    return pts, list(bases.values()), nb, nodes


_CACHE = {}


def _get():
    if "b" not in _CACHE:
        _CACHE["b"] = build()
    return _CACHE["b"]


def krug20():
    """Строки круга 20 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name20():
    """Точки двадцати кругов по имени; двойники `exd` точек с `dv` круга 20 — в открытии ворот (не в реестре)."""
    out = {**G19.all_by_name19(), **{p.name: p for p in krug20()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки (S4u, S4ux, S3f, S3x) — поле `bs`; у основ — None."""
    return None if name in BASES.values() else all_by_name20()[name].bs


if __name__ == "__main__":
    g = krug20()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G19.all_by_name19()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU20}
    assert cnt == {"PA": 4, "PB": 6, "PC": 4}, cnt
    print(len(g), "строк круга 20;", cnt, "новых с dv:", len(dv_points()), "макс. длина имени:", max(len(p.name) for p in g))
