"""Т-009, Л53: сетка круга 22 (CEL_KARTOCHKA.md, «Круг 22 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства RA–RC; все точки с `dv`; 4 + 4 + 6 = 14 сочетаний. Сетку не менять после просмотра.
Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S3x = `S3-H1-N50-MN-L-f0+xd+dm63a63top3wNu+dv`. Основа без дивидендов — имя без `+dv`, семейство `<RA>0` (для таблиц «рядом»;
в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила считает `cel_sel22` (P22).
RA (Г40): `tsK` — выход по времени: на закрытии K-й сессии после сессии входа цена закрытия не выше цены входа — позиция закрыта на последнем баре сессии; повторный вход — только после нового сигнала основы;
K {5; 10} × {S4u; S3x} = 4. Соседи — K 5 и 10.
RB (Г41): `pcK` — вход после подтверждения прибылью: позиция открывается на последнем баре первой сессии, начиная с K-й после сессии сигнала, в которую закрытие выше закрытия бара сигнала; выход — по основе;
K {3; 5} × {S4u; S3x} = 4. Соседи — K 3 и 5.
RC (Г38, Г39): запрет нового входа (вес 0; сигнал, появившийся при запрете, пропускается целиком): `bf100e0` — доля бумаг набора выше средней за 100 сессий меньше 0,5 (у S4u вместо `mf100e50`, у S3x добавлением);
`kr63e0`, `kr126e0` — ставка повышалась за W сессий (добавлением); × {S4u; S3x} = 6. Соседи: `kr63e0` и `kr126e0`; у `bf100e0` — нет.
Имя точки — основа с правилом перед рангом (`…+ts5+dm63a63top3wNu+dv`); у RC-S4u `mf100e50` заменено на `bf100e0`."""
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
import cel_grid21 as G21  # noqa: E402

FAMILY_RU22 = {"RA": "выход по времени (tsK)", "RB": "вход после подтверждения прибылью (pcK)", "RC": "запрет входа: ширина рынка и режим ставки (bf100e0, krWe0)"}
S4U, S4UX, S3F, S3X, BASES, RANK_TAG = G21.S4U, G21.S4UX, G21.S3F, G21.S3X, G21.BASES, G19.RANK_TAG
BASES22 = (S4U, S3X)
NODES = {"RA": [("ts", 5), ("ts", 10)], "RB": [("pc", 3), ("pc", 5)], "RC": [("bf", 100), ("kr", 63), ("kr", 126)]}
MF_RU = G21.MF_RU
RULE_RU = {
    "ts": "выход по времени: на закрытии {n}-й сессии после сессии входа цена закрытия не выше цены входа — позиция закрыта на последнем баре этой сессии; повторный вход — только после нового сигнала основы",
    "pc": "вход после подтверждения: позиция открывается на последнем баре первой сессии, начиная с {n}-й после сессии сигнала, в которую закрытие выше закрытия бара сигнала (сигнал ещё длинный); выход — по основе",
    "bf": "запрет входа: доля бумаг набора (с историей не короче {n} сес.) выше своей средней за {n} сес. меньше 0,5 (по прошлую сессию) — сигнал, появившийся при запрете, пропускается целиком",
    "kr": "запрет входа: ключевая ставка повышалась за последние {n} сес. (по прошлую сессию включительно) — сигнал, появившийся при запрете, пропускается целиком",
}


@dataclass(frozen=True)
class P22(G21.P21):
    """Точка круга 22: точка круга 21 (основа `bs`) с одним правилом. ts — K выхода по времени (0 — нет); pc — K подтверждения (0 — нет); ban — 1: `bf` / `kr` (окно в полях bf, kr) — запрет входа
    вместо неполного входа."""
    ts: int = 0
    pc: int = 0
    ban: int = 0


def to22(p, **kw):
    """P22 из точки P21 / P20 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G21.P21) if hasattr(p, f.name)}
    d.update(kw)
    return P22(**d)


def make22(base, key, n):
    """Точка с правилом key (ts | pc | bf | kr) и числом n на основе base (S4u | S3x), с `dv`."""
    p = G19.to19(G16.base_point(base), bs=base)
    tag = {"ts": f"+ts{n}", "pc": f"+pc{n}", "bf": f"+bf{n}e0", "kr": f"+kr{n}e0"}[key]
    fam, txt = {"ts": "RA", "pc": "RB", "bf": "RC", "kr": "RC"}[key], RULE_RU[key].format(n=n)
    kw = {key: n} if key in ("ts", "pc") else {key: n, "ban": 1}
    if key == "bf" and p.e5:
        nm, d, kw = p.name[:-3].replace("+mf100e50", tag), p.desc.replace(MF_RU, txt), {**kw, "e5": (), "rule": p.rule.replace("+mf100e50", tag)}             # S4u: запрет вместо `mf100e50`
    else:
        nm, d, kw = p.name[:-3].replace(RANK_TAG, tag + RANK_TAG), p.desc.replace("отбор:", txt + "; отбор:", 1), {**kw, "rule": p.rule + tag}
    assert nm != p.name[:-3] and d != p.desc, (base, key, n)
    return to22(p, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=p.cx + 1, bs=base, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, nb, new = {f: [] for f in FAMILY_RU22}, {}, {}
    for fam, specs in NODES.items():
        for b in BASES22:
            for key in dict.fromkeys(k for k, _ in specs):
                names = []
                for _, n in (s for s in specs if s[0] == key):
                    p = make22(b, key, n)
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


def krug22():
    """Строки круга 22 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name22():
    """Точки двадцати двух кругов по имени; двойники `exd` точек с `dv` круга 22 — в открытии ворот (не в реестре)."""
    out = {**G21.all_by_name21(), **{p.name: p for p in krug22()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки (S4u, S3x) — поле `bs`; у основ — None."""
    return None if name in BASES22 else all_by_name22()[name].bs


if __name__ == "__main__":
    g = krug22()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G21.all_by_name21()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU22}
    assert cnt == {"RA": 4, "RB": 4, "RC": 6}, cnt
    print(len(g), "строк круга 22;", cnt, "новых с dv:", len(dv_points()), "макс. длина имени:", max(len(p.name) for p in g))
