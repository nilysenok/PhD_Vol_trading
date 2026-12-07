"""Т-009, Л44: сетка круга 16 (CEL_KARTOCHKA.md, «Круг 16 — сетка разработки», объявлена 07.12.2026 до счёта) — семейства KA–KE; все точки с `dv`; 12 + 4 + 12 + 4 + 4 = 36 сочетаний. Сетку не менять после просмотра.
Основы (все — точки круга 15 и ранее, `cel_grid15`): S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S4ux = S4u с `xd`, S3f = `S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv`, S3x = S3f с `xd`.
Основа без дивидендов — имя без `+dv`, семейство `<KA>0` (для таблиц «рядом»; в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот).
Имя: имя основы с правилом перед рангом: `…+hy{K}+dm63a63top3wNu+dv` (KA: отбор с памятью, K — ранг, до которого бумага остаётся), `…+qr+…` (KB: пересмотр отбора в первую сессию квартала), `…+lq{M}+…` (KC: отбор среди
M самых ликвидных по обороту), `…+eo+…` (KD: вход на первом баре следующей сессии), `…+mh{H}+…` (KE: запрет выхода первые H сессий). Правила считает `cel_sel16` (P16).
Соседи для K: KA — шаг по K (основа = 3 — 4 — 5 — 6) при той же основе; KB — основа (месячный пересмотр); KC — шаг по M (8 — 10 — 12 — 17 = основа); KD — нет (K_k = мера точки); KE — H 3 и 5 друг для друга."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid14 as G14  # noqa: E402
import cel_grid15 as G15  # noqa: E402

FAMILY_RU16 = {"KA": "отбор с памятью (бумага остаётся, пока ранг не хуже K)", "KB": "пересмотр отбора раз в квартал", "KC": "отбор только среди самых ликвидных (оборот в рублях)",
               "KD": "вход на первом баре следующей сессии", "KE": "запрет выхода в первые H сессий после входа"}
S4U, S3F = G15.S4U, G15.S3_FIXED
S4UX, S3X = "S4-H4-p40-m3-L-f0+mf100e50+uDN50+xd+dm63a63top3wNu+dv", "S3-H1-N50-MN-L-f0+xd+dm63a63top3wNu+dv"
BASES = {"S4u": S4U, "S4ux": S4UX, "S3f": S3F, "S3x": S3X}
RANK_TAG = "+dm63a63top3wNu"
HY_K, LQ_M, MH_H = (4, 5, 6), (8, 10, 12), (3, 5)
PER_RU = {"M": "месяц", "Q": "первая сессия квартала"}


@dataclass(frozen=True)
class P16(G15.P15):
    """Точка круга 16: точка круга 15 (основа `bs`) с одним новым правилом. hy — K (бумага прошлого отбора остаётся при ранге не хуже K); qr — пересмотр в первую сессию квартала; lq — число самых ликвидных бумаг M;
    eo — вход на первом баре следующей сессии; mh — запрет выхода первые H сессий; bs — имя основы с `dv` (S4u, S4ux, S3f, S3x)."""
    hy: int = 0
    qr: bool = False
    lq: int = 0
    eo: bool = False
    mh: int = 0
    bs: str = ""


def rule_of(hy=0, qr=False, lq=0, eo=False, mh=0):
    """(метка имени, описание правила)."""
    if hy:
        return f"hy{hy}", f"отбор с памятью: бумага прошлого отбора остаётся, если её ранг не хуже {hy} и выполнено условие абсолютного моментума; свободные места занимают лучшие по рангу"
    if qr:
        return "qr", "пересмотр отбора в первую сессию квартала"
    if lq:
        return f"lq{lq}", f"отбор только среди {lq} бумаг с наибольшим медианным дневным оборотом в рублях (объём × цена) за 252 сес. по прошлую сессию"
    if eo:
        return "eo", "вход исполняется на первом баре следующей сессии после бара сигнала, если состояние ещё длинное"
    return f"mh{mh}", f"после входа сигнал выхода не исполняется первые {mh} сес. (исполняется на первом баре после срока, если состояние не длинное)"


def base_point(name):
    """Основа (точка P15 с `dv`) по имени: S4u, S4ux — `cel_grid15.make15`, S3f, S3x — `cel_grid15.make15_s3` (в `all_by_name15` одноимённая точка может быть объектом прежнего круга без полей P15)."""
    p = {S4U: lambda: G15.make15("JA", e5=(100, 0.5)), S4UX: lambda: G15.make15("JC", e5=(100, 0.5), xe="xd"), S3F: lambda: G15.make15_s3("JE"), S3X: lambda: G15.make15_s3("JE", xe="xd")}[name]()
    assert p.name == name
    return p


def make16(fam, base, dv="dv", **rule):
    """P16 на основе точки `base` (имя из BASES.values(), с `dv`) с правилом rule (hy | qr | lq | eo | mh); dv = '' — основа без дивидендов (семейство `<fam>0`)."""
    p0 = base_point(base)
    tag, ru = rule_of(**rule)
    nm = p0.name[:-3].replace(RANK_TAG, f"+{tag}{RANK_TAG}")
    desc = p0.desc.replace("отбор:", ru + "; отбор:", 1)
    if rule.get("qr"):
        desc = desc.replace("пересмотр: месяц", "пересмотр: " + PER_RU["Q"])
    d = {f.name: getattr(p0, f.name) for f in fields(G15.P15) if hasattr(p0, f.name)}                      # основа — точка круга 13–15: недостающие поля P15 (rw, cd, dn, xe, pu, pq) — по умолчанию
    d.update(name=nm + "+dv", fam=fam, base=nm, src=nm, desc=desc, cx=p0.cx + 1)
    p = P16(**d, bs=base, **rule)
    return p if dv else G13.to_base13(p)


def chain(nb, names):
    """Соседи по порядку в цепочке names (шаг на один узел)."""
    G14.link(nb, names)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    have = set(G15.all_by_name15())
    nodes, nb, new = {f: [] for f in FAMILY_RU16}, {}, {}

    def add(fam, base, **rule):
        p = make16(fam, base, **rule)
        nodes[fam].append(p.name)
        if p.name not in have:
            new.setdefault(p.name, p)
        return p.name

    for b in BASES.values():                                                                                   # KA: K 3 (основа) — 4 — 5 — 6
        chain(nb, [b] + [add("KA", b, hy=k) for k in HY_K])
    for b in BASES.values():                                                                                   # KB
        chain(nb, [b, add("KB", b, qr=True)])
    for b in BASES.values():                                                                                   # KC: M 8 — 10 — 12 — 17 (основа)
        chain(nb, [add("KC", b, lq=m) for m in LQ_M] + [b])
    for b in BASES.values():                                                                                   # KD
        add("KD", b, eo=True)
    for b in (S4U, S3F):                                                                                       # KE
        chain(nb, [add("KE", b, mh=h) for h in MH_H])
    for b in BASES.values():
        nb.pop(b, None)                                                                                        # основа — сосед узлов, но не узел круга 16: её K_k считается в своём круге
    pts = list(new.values())
    bases = {}
    for p in pts:
        q = G13.to_base13(p)
        if q.name not in have:
            bases.setdefault(q.name, q)
    return pts, list(bases.values()), nb, nodes


_CACHE = {}


def _get():
    if "b" not in _CACHE:
        _CACHE["b"] = build()
    return _CACHE["b"]


def krug16():
    """Строки круга 16 по номерам: новые точки с `dv`, затем основы без дивидендов."""
    new, bases, _, _ = _get()
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name16():
    """Точки шестнадцати кругов по имени; двойники `exd` точек с `dv` круга 16 — в открытии ворот (не в реестре)."""
    out = {**G15.all_by_name15(), **{p.name: p for p in krug16()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


if __name__ == "__main__":
    g = krug16()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G15.all_by_name15()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU16}
    assert cnt == {"KA": 12, "KB": 4, "KC": 12, "KD": 4, "KE": 4}, cnt
    print(len(g), "строк круга 16;", cnt, "новых с dv:", len(dv_points()))
