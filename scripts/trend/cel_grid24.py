"""Т-009, Л56: сетка круга 24 (CEL_KARTOCHKA.md, «Круг 24 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства TA–TC; все точки с `dv`; 4 + 4 + 2 = 10 сочетаний. Сетку не менять после просмотра.
Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S3x = `S3-H1-N50-MN-L-f0+xd+dm63a63top3wNu+dv`. Основа без дивидендов — имя без `+dv`, семейство `<TA>0` (для таблиц «рядом»;
в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила считает `cel_sel24` (P24).
TA (Г45): `top4`, `top5` — четыре и пять мест, вес места 1/4 и 1/5 (имя: `…+dm63a63top4wNu+dv`); ранг, `a63`, пересмотр — как у основы; × {S4u; S3x} = 4. Соседи — `top4` и `top5` при той же основе.
  Точек с такими именами в реестре до круга 24 нет (проверено по имени: ранние круги считали top4/top5 на других основах) — все 4 считаются заново.
TB (Г46): `hhW` — ранг: цена закрытия прошлой сессии / наибольшая цена закрытия за W сессий по прошлую включительно (W сессий: прошлая и W − 1 перед ней); история короче W сессий — бумага в ранг не входит;
  условие `a63` — как у основы; W {126; 252} × {S4u; S3x} = 4; имя — `dm63` заменено на `hhW` (`…+hh126a63top3wNu+dv`). Соседи — W 126 и 252.
TC (Г47): `sx1` — в тройку берутся бумаги по рангу основы сверху вниз, бумага пропускается, если её отрасль уже занята среди взятых; ЗАТЕМ условие `a63` — как у основы (не прошедшая место держит в деньгах);
  × {S4u; S3x} = 2, без соседей (собственная мера). Карта «бумага → отрасль» — `INDUSTRY` ниже, составлена по эмитенту до счёта.
Имя точки — основа с правилом перед рангом (`…+sx1+dm63a63top3wNu+dv`); у TA и TB — число мест и ранг внутри ранговой части имени."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid14 as G14  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_grid23 as G23  # noqa: E402

FAMILY_RU24 = {"TA": "число мест (top4, top5)", "TB": "ранг: близость к годовому максимуму (hhW)", "TC": "не больше одной бумаги на отрасль (sx1)"}
S4U, S4UX, S3F, S3X, BASES, RANK_TAG = G23.S4U, G23.S4UX, G23.S3F, G23.S3X, G23.BASES, G19.RANK_TAG
BASES24 = (S4U, S3X)
NODES = {"TA": [("top", 4), ("top", 5)], "TB": [("hh", 126), ("hh", 252)], "TC": [("sx", 1)]}
# Карта «бумага → отрасль» (отрасли карточки круга 24), составлена ДО счёта по эмитенту набора из 17 бумаг. Печатается в документе круга.
INDUSTRY = {"LKOH": "нефть и газ", "NVTK": "нефть и газ", "TATN": "нефть и газ",
            "SBER": "банки и финансы", "VTBR": "банки и финансы", "MOEX": "банки и финансы",
            "ALRS": "металлы и добыча", "MTLR": "металлы и добыча",
            "HYDR": "электроэнергетика", "IRAO": "электроэнергетика", "OGKB": "электроэнергетика",
            "MTSS": "телеком", "RTKM": "телеком",
            "MGNT": "розница и потребительский сектор",
            "AFLT": "транспорт",
            "PHOR": "химия и удобрения",
            "LSRG": "прочее"}
RULE_RU = {
    "top": "{n} места по 1/{n} капитала (ранг, условие абсолютного моментума и пересмотр — как у основы)",
    "hh": "ранг — близость к годовому максимуму: цена закрытия прошлой сессии / наибольшая цена закрытия за {n} сес. по прошлую включительно (история короче {n} сес. — бумага не в ранге)",
    "sx": "не больше одной бумаги на отрасль: бумаги берутся по рангу сверху вниз, бумага пропускается, если её отрасль уже занята среди взятых; затем условие абсолютного моментума",
}


@dataclass(frozen=True)
class P24(G23.P23):
    """Точка круга 24: точка круга 23 (основа `bs`) с одним правилом. hh — окно W ранга `hhW` (0 — ранг по доходности за 63 сессии); sx — 1: не больше одной бумаги на отрасль; число мест — `opts` (`top`)."""
    hh: int = 0
    sx: int = 0


def to24(p, **kw):
    """P24 из точки P23 / P22 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G23.P23) if hasattr(p, f.name)}
    d.update(kw)
    return P24(**d)


def make24(base, key, n):
    """Точка с правилом key (top | hh | sx) и числом n на основе base (S4u | S3x), с `dv`."""
    p = G19.to19(G16.base_point(base), bs=base)
    stem, txt = p.name[:-3], RULE_RU[key].format(n=n)
    fam = {"top": "TA", "hh": "TB", "sx": "TC"}[key]
    if key == "top":
        nm, d = stem.replace("top3wNu", f"top{n}wNu"), p.desc.replace("топ-3", f"топ-{n}").replace("отбор:", txt + "; отбор:", 1)
        kw = {"opts": tuple((k, n if k == "top" else v) for k, v in p.opts)}
    elif key == "hh":
        nm, d = stem.replace("+dm63a63", f"+hh{n}a63"), p.desc.replace("ранг — доходность за 63 сес.", txt)
        kw = {"hh": n, "rk": f"hh{n}a63"}
    else:
        nm, d = stem.replace(RANK_TAG, "+sx1" + RANK_TAG), p.desc.replace("отбор:", txt + "; отбор:", 1)
        kw = {"sx": 1, "rule": p.rule + "+sx1"}
    assert nm != stem and d != p.desc and "+dm63a63top3wNu" in stem, (base, key, n)
    return to24(p, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=p.cx + 1, bs=base, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, nb, new = {f: [] for f in FAMILY_RU24}, {}, {}
    for fam, specs in NODES.items():
        for b in BASES24:
            for key in dict.fromkeys(k for k, _ in specs):
                names = []
                for _, n in (s for s in specs if s[0] == key):
                    p = make24(b, key, n)
                    nodes[fam].append(p.name)
                    new.setdefault(p.name, p)
                    names.append(p.name)
                if len(names) > 1:
                    G14.link(nb, names)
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


def krug24():
    """Строки круга 24 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name24():
    """Точки двадцати четырёх кругов по имени; двойники `exd` точек с `dv` круга 24 — в открытии ворот (не в реестре)."""
    out = {**G23.all_by_name23(), **{p.name: p for p in krug24()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки (S4u, S3x) — поле `bs`; у основ — None."""
    return None if name in BASES24 else all_by_name24()[name].bs


if __name__ == "__main__":
    g = krug24()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G23.all_by_name23()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU24}
    assert cnt == {"TA": 4, "TB": 4, "TC": 2}, cnt
    print(len(g), "строк круга 24;", cnt, "новых с dv:", len(dv_points()), "макс. длина имени:", max(len(p.name) for p in g))
