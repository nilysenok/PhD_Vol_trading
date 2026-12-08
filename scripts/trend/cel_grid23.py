"""Т-009, Л54: сетка круга 23 (CEL_KARTOCHKA.md, «Круг 23 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства SA–SC; все точки с `dv`; 4 + 4 + 3 = 11 сочетаний по карточке и 4 точки второго
прочтения SA (всего 15 новых точек с `dv`). Сетку не менять после просмотра.
Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S3x = `S3-H1-N50-MN-L-f0+xd+dm63a63top3wNu+dv`. Основа без дивидендов — имя без `+dv`, семейство `<SA>0` (для таблиц «рядом»;
в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила считает `cel_sel23` (P23).
SA (Г42): `spW` — бумага допускается в отбор и к позиции, только если сумма дневных доходностей сигнала основы на этой бумаге (без отбора и без фильтра рынка, вес 1, комиссия на сменах, дивиденды как в `dv`)
за последние W сессий по прошлую включительно больше нуля; W {126; 252} × {S4u; S3x} = 4; проверка — на дату пересмотра отбора (прочтение 1, карточка). Второе прочтение `spWd` — проверка ЕЖЕДНЕВНО: отбор
как у `spW`, но позиция бумаги снимается в любую сессию, где сумма за W сессий (по прошлую включительно) не больше нуля, и возвращается, когда она снова больше нуля (место не отдаётся) — ещё 4 точки.
SB (Г43): `w1` — пересмотр отбора в первую сессию каждой календарной недели, `w2` — каждой второй недели (счёт недель — от недели первой сессии календаря рынка, она «нулевая»; пересмотр — в первую
сессию двухнедельного периода) вместо месяца × {S4u; S3x} = 4. Соседи — `w1` и `w2`.
SC (Г44): `aDN50`, `aDN100` — S4u: позиция только при длинной полосе И длинном канале Дончиана H1 (вместо объединения `uDN50`), 2 точки, соседи друг другу; `aST` — S3x: позиция только при длинном
канале (после `xd`) И длинной полосе Supertrend H4 p40 m3 той же бумаги по последнему закрытому четырёхчасовому бару, 1 точка, собственная мера.
Имя точки — основа с правилом перед рангом (`…+sp126+dm63a63top3wNu+dv`); у SC-S4u `uDN50` заменено на `aDN50` / `aDN100`."""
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
import cel_grid22 as G22  # noqa: E402

FAMILY_RU23 = {"SA": "допуск по прибыльности сигнала на бумаге (spW, spWd)", "SB": "частота пересмотра отбора (w1, w2)", "SC": "два разнородных сигнала одновременно (aDN, aST)"}
S4U, S4UX, S3F, S3X, BASES, RANK_TAG = G22.S4U, G22.S4UX, G22.S3F, G22.S3X, G22.BASES, G19.RANK_TAG
BASES23 = (S4U, S3X)
NODES = {"SA": [("sp", 126), ("sp", 252), ("spd", 126), ("spd", 252)], "SB": [("w", 1), ("w", 2)], "SC": [("dn", 50), ("dn", 100), ("st", 0)]}
ONLY = {"dn": S4U, "st": S3X}                                                       # правило применимо только к своей основе
DN_RU = "второй сигнал: канал Дончиана H1 N=50 (вход под тем же фильтром)"
RULE_RU = {
    "sp": "допуск по сигналу: бумага допускается в отбор и к позиции, только если сумма дневных доходностей сигнала основы на ней (без отбора и фильтра рынка, вес 1, комиссия и дивиденды) за последние {n} сес. "
          "по прошлую включительно больше нуля (история короче {n} сес. — не допускается); проверка — на дату пересмотра отбора",
    "spd": "допуск по сигналу, проверка ежедневно: отбор как при допуске на дату пересмотра ({n} сес.), позиция бумаги снимается в сессию, где сумма за {n} сес. по прошлую включительно не больше нуля, и возвращается, "
           "когда она снова больше нуля",
    "w": {1: "пересмотр отбора: первая сессия каждой календарной недели", 2: "пересмотр отбора: первая сессия каждого двухнедельного периода (недели — от недели первой сессии календаря рынка)"},
    "dn": "совместный сигнал: полоса Supertrend И канал Дончиана H1 N={n} одновременно (вход под тем же фильтром)",
    "st": "совместный сигнал: канал после `xd` И полоса Supertrend H4 p40 m3 той же бумаги по последнему закрытому четырёхчасовому бару",
}


@dataclass(frozen=True)
class P23(G22.P22):
    """Точка круга 23: точка круга 22 (основа `bs`) с одним правилом. spw — окно W допуска по сигналу (0 — нет); spd — 1: проверка ежедневно (второе прочтение); wk — пересмотр отбора: 1 — каждую неделю,
    2 — каждую вторую (0 — раз в месяц); ag — `dn` (полоса И канал, окно канала в поле dn) | `st` (канал И Supertrend H4)."""
    spw: int = 0
    spd: int = 0
    wk: int = 0
    ag: str = ""


def to23(p, **kw):
    """P23 из точки P22 / P21 / P19 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G22.P22) if hasattr(p, f.name)}
    d.update(kw)
    return P23(**d)


def make23(base, key, n):
    """Точка с правилом key (sp | spd | w | dn | st) и числом n на основе base (S4u | S3x), с `dv`."""
    assert ONLY.get(key, base) == base, (base, key)
    p = G19.to19(G16.base_point(base), bs=base)
    txt = RULE_RU[key][n] if key == "w" else RULE_RU[key].format(n=n)
    fam = {"sp": "SA", "spd": "SA", "w": "SB", "dn": "SC", "st": "SC"}[key]
    tag = {"sp": f"+sp{n}", "spd": f"+sp{n}d", "w": f"+w{n}", "dn": f"+aDN{n}", "st": "+aST"}[key]
    kw = {"sp": {"spw": n}, "spd": {"spw": n, "spd": 1}, "w": {"wk": n}, "dn": {"dn": n, "ag": "dn"}, "st": {"ag": "st"}}[key]
    if key == "dn":
        assert "+uDN50" in p.name and DN_RU in p.desc
        nm, d, kw = p.name[:-3].replace("+uDN50", tag), p.desc.replace(DN_RU, txt), {**kw, "rule": p.rule.replace("+uDN50", tag)}
    else:
        nm, d, kw = p.name[:-3].replace(RANK_TAG, tag + RANK_TAG), p.desc.replace("отбор:", txt + "; отбор:", 1), {**kw, "rule": p.rule + tag}
    assert nm != p.name[:-3] and d != p.desc, (base, key, n)
    return to23(p, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=p.cx + 1, bs=base, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, nb, new = {f: [] for f in FAMILY_RU23}, {}, {}
    for fam, specs in NODES.items():
        for b in BASES23:
            for key in dict.fromkeys(k for k, _ in specs if ONLY.get(k, b) == b):
                names = []
                for _, n in (s for s in specs if s[0] == key):
                    p = make23(b, key, n)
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


def krug23():
    """Строки круга 23 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name23():
    """Точки двадцати трёх кругов по имени; двойники `exd` точек с `dv` круга 23 — в открытии ворот (не в реестре)."""
    out = {**G22.all_by_name22(), **{p.name: p for p in krug23()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки (S4u, S3x) — поле `bs`; у основ — None."""
    return None if name in BASES23 else all_by_name23()[name].bs


if __name__ == "__main__":
    g = krug23()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G22.all_by_name22()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU23}
    assert cnt == {"SA": 8, "SB": 4, "SC": 3}, cnt
    print(len(g), "строк круга 23;", cnt, "новых с dv:", len(dv_points()), "макс. длина имени:", max(len(p.name) for p in g))
