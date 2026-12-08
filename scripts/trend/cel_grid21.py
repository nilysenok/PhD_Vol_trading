"""Т-009, Л52: сетка круга 21 (CEL_KARTOCHKA.md, «Круг 21 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства QA–QD; все точки с `dv`; 4 + 4 + 4 + 4 = 16 сочетаний. Сетку не менять после просмотра.
Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S3x = `S3-H1-N50-MN-L-f0+xd+dm63a63top3wNu+dv`. Основа без дивидендов — имя без `+dv`, семейство `<QA>0` (для таблиц «рядом»;
в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила считает `cel_sel21` (P21).
QA (Г37): `rsN` — позиция допускается, только если отношение закрытия бумаги к IMOEX выше своей простой средней за N сессий (по прошлую сессию); иначе место в деньгах; N {50; 100} × {S4u; S3x} = 4. Соседи — N 50 и 100.
QB (Г38): `bfNe50` — мягкий фильтр по ширине рынка (доля бумаг набора выше своей средней за N сессий; ниже 0,5 — новые входы половиной веса); у S4u вместо `mf100e50`, у S3x добавлением; N {100; 200} × {S4u; S3x} = 4.
QC (Г39): `krWe50` — ключевая ставка повышалась за последние W сессий: новые входы половиной веса, добавлением к основе; W {63; 126} × {S4u; S3x} = 4. Соседи — W 63 и 126.
QD (Г36): `esW` — (закрытие сейчас − закрытие W сессий назад) / сумма модулей дневных изменений за W сессий, со знаком; W {63; 126} × {S4u; S3x} = 4.
Имя точки — основа с правилом перед рангом (`…+rs50+dm63a63top3wNu+dv`); у QB-S4u `mf100e50` заменено на `bf100e50`; у QD — `dm63` заменено на `esW`."""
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
import cel_grid20 as G20  # noqa: E402

FAMILY_RU21 = {"QA": "сила бумаги относительно индекса (rsN)", "QB": "ширина рынка (bfNe50)", "QC": "режим ключевой ставки (krWe50)", "QD": "прямолинейность движения вверх (esW, со знаком)"}
S4U, S4UX, S3F, S3X, BASES, RANK_TAG = G20.S4U, G20.S4UX, G20.S3F, G20.S3X, G20.BASES, G19.RANK_TAG
BASES21 = (S4U, S3X)
WINDOWS = {"QA": (50, 100), "QB": (100, 200), "QC": (63, 126), "QD": (63, 126)}
MF_RU = "неполный вход: IMOEX ниже SMA 100 — вход с весом × 0.5"
RULE_RU = {
    "rs": "условие позиции: отношение закрытия бумаги к IMOEX выше своей простой средней за {n} сес. (по прошлую сессию); иначе место в деньгах (история короче {n} сес. — условие не выполнено)",
    "bf": "неполный вход: доля бумаг набора (с историей не короче {n} сес.) выше своей средней за {n} сес. меньше 0,5 (по прошлую сессию) — вход с весом × 0.5",
    "kr": "неполный вход: ключевая ставка повышалась за последние {n} сес. (по прошлую сессию включительно) — вход с весом × 0.5",
}
ES_RU = "ранг — (закрытие сейчас − закрытие {n} сес. назад) / сумма модулей дневных изменений закрытия за {n} сес. (со знаком)"


@dataclass(frozen=True)
class P21(G20.P20):
    """Точка круга 21: точка круга 20 (основа `bs`) с одним правилом. rs — окно N условия «отношение к IMOEX выше средней» (0 — нет); bf — окно N ширины рынка (в имени `bfNe50`; 0 — нет); kr — окно W повышения
    ставки (0 — нет); ранг `esW` — поле `rn` (`es63` | `es126`)."""
    rs: int = 0
    bf: int = 0
    kr: int = 0


def to21(p, **kw):
    """P21 из точки P20 / P19 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G20.P20) if hasattr(p, f.name)}
    d.update(kw)
    return P21(**d)


def make21(base, fam, n):
    """Точка семейства fam (QA | QB | QC | QD) с окном n на основе base (S4u | S3x), с `dv`."""
    p = G19.to19(G16.base_point(base), bs=base)
    nm, d, kw = p.name[:-3], p.desc, {}
    if fam == "QD":
        nm, d, kw = nm.replace("+dm63a63", f"+es{n}a63"), d.replace("ранг — доходность за 63 сес.", ES_RU.format(n=n)), {"rn": f"es{n}"}
    else:
        key = {"QA": "rs", "QB": "bf", "QC": "kr"}[fam]
        tag = {"QA": f"+rs{n}", "QB": f"+bf{n}e50", "QC": f"+kr{n}e50"}[fam]
        txt = RULE_RU[key].format(n=n)
        if fam == "QB" and p.e5:
            nm, d, kw = nm.replace("+mf100e50", tag), d.replace(MF_RU, txt), {"e5": (), "rule": p.rule.replace("+mf100e50", tag)}      # S4u: ширина вместо `mf100e50`
        else:
            nm, d, kw = nm.replace(RANK_TAG, tag + RANK_TAG), d.replace("отбор:", txt + "; отбор:", 1), {"rule": p.rule + tag}
        kw[key] = n
    assert nm != p.name[:-3] and d != p.desc, (base, fam, n)
    return to21(p, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=p.cx + 1, bs=base, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, nb, new = {f: [] for f in FAMILY_RU21}, {}, {}
    for fam, ws in WINDOWS.items():
        for b in BASES21:
            names = []
            for w in ws:
                p = make21(b, fam, w)
                nodes[fam].append(p.name)
                new.setdefault(p.name, p)
                names.append(p.name)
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


def krug21():
    """Строки круга 21 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name21():
    """Точки двадцати одного круга по имени; двойники `exd` точек с `dv` круга 21 — в открытии ворот (не в реестре)."""
    out = {**G20.all_by_name20(), **{p.name: p for p in krug21()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки (S4u, S3x) — поле `bs`; у основ — None."""
    return None if name in BASES21 else all_by_name21()[name].bs


if __name__ == "__main__":
    g = krug21()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G20.all_by_name20()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU21}
    assert cnt == {"QA": 4, "QB": 4, "QC": 4, "QD": 4}, cnt
    print(len(g), "строк круга 21;", cnt, "новых с dv:", len(dv_points()), "макс. длина имени:", max(len(p.name) for p in g))
