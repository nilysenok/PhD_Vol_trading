"""Т-009, Л48: сетка круга 19 (CEL_KARTOCHKA.md, «Круг 19 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства NA–ND; все точки с `dv`; 5 + 8 + 4 + 2 = 19 сочетаний. Сетку не менять после просмотра.
Основы — как в круге 18: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S4ux = S4u с `xd`, S3f = `S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv`, S3x = S3f с `xd`. Основа без дивидендов — имя без `+dv`,
семейство `<NA>0` (для таблиц «рядом»; в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила считает `cel_sel19` (P19).
NA (S3): S3x + {`nt15g2`; `nt10g3`; `nt20g3`; `be5`; `be10`} — выход по времени (круг 11) и защита безубытка (круг 13) на состоянии канала, затем `xd` (выход — на последнем баре сессии):
  `S3-H1-N50-MN-L-f0+xd+nt15g2+dm63a63top3wNu+dv`. Соседей нет (K_k = мера точки).
NB (Г30): `p2` — в отбор попадает бумага, бывшая в тройке по рангу на этом и на прошлом пересмотре; `pq5` — бумага тройки, бывшая на прошлом пересмотре в пятёрке по рангу; свободные места — в деньгах; на S4u, S4ux,
  S3f, S3x: `…+p2+dm63a63top3wNu+dv`. Соседи — `p2` и `pq5` друг для друга при той же основе.
NC (Г31): ранг `rbW` — остаточный моментум: доходность бумаги за W сессий минус бета × доходность IMOEX за те же сессии (бета — по дневным доходностям за 126 сессий; короче 126 сессий — бумага не в ранге); условие
  абсолютного моментума — как в `dm63a63`; W {63; 126} × {S4u; S3x}: `…+rb63a63top3wNu+dv`. Соседи — W 63 и 126 при той же основе.
ND (Г32): `xo` — выход исполняется на первом баре следующей сессии после бара сигнала выхода (если к нему состояние снова длинное — выход отменяется) на S4u и S3f: `…+xo+dm63a63top3wNu+dv`. Соседей нет."""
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

FAMILY_RU19 = {"NA": "S3x: выход по времени и защита безубытка (малые правки)", "NB": "устойчивость отбора (p2, pq5)", "NC": "остаточный моментум в ранге (rbW)", "ND": "выход на первом баре следующей сессии (xo)"}
S4U, S4UX, S3F, S3X, BASES, RANK_TAG = G18.S4U, G18.S4UX, G18.S3F, G18.S3X, G18.BASES, G18.RANK_TAG
NA_RULES = (("nt", (15, 0.02)), ("nt", (10, 0.03)), ("nt", (20, 0.03)), ("be", 0.05), ("be", 0.10))
NC_W, ND_BASES = (63, 126), (S4U, S3F)
SP_RU = {"p2": "в отбор попадает бумага, бывшая в тройке по рангу на этом и на прошлом пересмотре; свободные места — в деньгах",
         "q5": "в отбор попадает бумага тройки, бывшая на прошлом пересмотре в пятёрке по рангу; свободные места — в деньгах"}


@dataclass(frozen=True)
class P19(G18.P18):
    """Точка круга 19: точка круга 18 (основа `bs`) с одним правилом. sp — устойчивость отбора: `p2` (тройка на этом и прошлом пересмотре) | `q5` (тройка, прошлый пересмотр — пятёрка); rb — окно W остаточного
    моментума в ранге (0 — ранг по доходности); xo — выход на первом баре следующей сессии."""
    sp: str = ""
    rb: int = 0
    xo: bool = False


def to19(p, **kw):
    """P19 из точки P18 / P17 / P16 / P15 (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G18.P18) if hasattr(p, f.name)}
    d.update(kw)
    return P19(**d)


def retag19(p, bs, fam, tag, desc, rank="", cx=1, **kw):
    """P19 от точки p (с `dv`): правило `tag` ставится перед рангом; rank — другой ранг вместо `dm63a63` (имя и описание); desc — описание правила (перед описанием отбора)."""
    nm = p.name[:-3].replace(RANK_TAG, f"{tag}{RANK_TAG}")
    d = p.desc.replace("отбор:", desc + "; отбор:", 1) if desc else p.desc
    if rank:
        nm, d = nm.replace("+dm63a63", f"+{rank}"), d.replace("ранг — доходность за 63 сес.", RB_RU[rank])
    return to19(p, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=p.cx + cx, bs=bs, **({"rk": rank} if rank else {}), **kw)


RB_RU = {f"rb{w}a63": f"ранг — остаточный моментум: доходность за {w} сес. минус бета × доходность IMOEX (бета — за 126 сес.)" for w in NC_W}


def make_na(rule, g):
    """NA: S3x с выходом по времени `nt{T}g{g %}` либо защитой безубытка `be{G %}`."""
    p = G18.s3_point("NA", 50, "xd")
    if rule == "nt":
        tag, desc, kw = f"+nt{g[0]}g{G13.pct(g[1])}", f"выход по времени: через {g[0]} сес. закрытие не выше входа × (1 + {G13.pct(g[1])} %); затем выход только на последнем баре сессии", {"nt": g}
    else:
        tag, desc, kw = f"+be{G13.pct(g)}", f"защита безубытка: после закрытия не ниже входа × (1 + {G13.pct(g)} %) выход при закрытии не выше входа; затем выход только на последнем баре сессии", {"be": g}
    return retag19(p, S3X, "NA", tag, desc, **kw)


def make_nb(base, sp):
    """NB: основа S4u / S4ux / S3f / S3x с правилом устойчивости отбора `p2` | `pq5`."""
    return retag19(to19(G16.base_point(base), bs=base), base, "NB", "+" + ("p2" if sp == "p2" else "pq5"), SP_RU[sp], sp=sp)


def make_nc(base, w):
    """NC: основа S4u / S3x с рангом по остаточному моментуму `rbW`."""
    return retag19(to19(G16.base_point(base), bs=base), base, "NC", "", "", rank=f"rb{w}a63", rb=w)


def make_nd(base):
    """ND: основа S4u / S3f с выходом на первом баре следующей сессии `xo`."""
    return retag19(to19(G16.base_point(base), bs=base), base, "ND", "+xo", "выход исполняется на первом баре следующей сессии после бара сигнала выхода (если к нему состояние снова длинное — выход отменяется)", xo=True)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, nb, new = {f: [] for f in FAMILY_RU19}, {}, {}

    def add(p):
        nodes[p.fam].append(p.name)
        new.setdefault(p.name, p)
        return p.name

    for rule, g in NA_RULES:                                                                                  # NA
        add(make_na(rule, g))
    for b in BASES.values():                                                                                  # NB: p2 и pq5 друг для друга при той же основе
        G18.link_all(nb, [add(make_nb(b, "p2")), add(make_nb(b, "q5"))])
    for b in (S4U, S3X):                                                                                      # NC: W 63 и 126
        G14.link(nb, [add(make_nc(b, w)) for w in NC_W])
    for b in ND_BASES:                                                                                        # ND
        add(make_nd(b))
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


def krug19():
    """Строки круга 19 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name19():
    """Точки девятнадцати кругов по имени; двойники `exd` точек с `dv` круга 19 — в открытии ворот (не в реестре)."""
    out = {**G18.all_by_name18(), **{p.name: p for p in krug19()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки (S4u, S4ux, S3f, S3x) — поле `bs`; у основ — None."""
    return None if name in BASES.values() else all_by_name19()[name].bs


if __name__ == "__main__":
    g = krug19()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G18.all_by_name18()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU19}
    assert cnt == {"NA": 5, "NB": 8, "NC": 4, "ND": 2}, cnt
    print(len(g), "строк круга 19;", cnt, "новых с dv:", len(dv_points()), "макс. длина имени:", max(len(p.name) for p in g))
