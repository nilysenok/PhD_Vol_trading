"""Т-009, Л45: сетка круга 17 (CEL_KARTOCHKA.md, «Круг 17 — сетка разработки», объявлена 07.12.2026 до счёта) — семейства LA–LE; все точки с `dv`; 5 + 6 + 6 + 4 + 10 = 31 сочетание. Сетку не менять после просмотра.
Основы — как в круге 16: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S4ux = S4u с `xd`, S3f = `S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv`, S3x = S3f с `xd`. Основа без дивидендов — имя без `+dv`,
семейство `<LA>0` (для таблиц «рядом»; в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот).
LA (S3): S3x с длиной канала N {40; 45; 55; 60; 75} (M = N): `S3-H1-N{N}-MN-L-f0+xd+dm63a63top3wNu+dv`. LB (S4): фильтр `mf100e` | `mf50e` | `mf200e` (жёсткий, на вход) вместо `mf100e50` × {без `xd`; с `xd`};
четыре из шести узлов уже в реестре (JA: три без `xd`; JC: `mf100e` с `xd`) — новые только две. LC: `tpG` (`cel_sel17`) на S4u и S3x, G {15; 25; 40} %: `…+tp{G}+dm63a63top3wNu+dv`. LD (S4): веса `wS50`
(`…top3wS50+dv`) × фильтр {`mf100e`; `mf100e50`} × {без `xd`; с `xd`}. LE (S4): S4u (и S4ux) с каналом N {40; 60; 75} (`uDN{N}`) и полосой p {30; 50} (m3), по одному изменению.
Соседи для K: LA — шаг по N (40 — 45 — 50 (основа) — 55 — 60 — 75); LB — шаг по L (50 — 100 — 200) при том же режиме выхода; LC — шаг по G (15 — 25 — 40) при той же основе; LD — два фильтра друг для друга при том же
режиме выхода; LE — шаг по N (40 — 50 (основа) — 60 — 75) и по p (30 — 40 (основа) — 50) при том же режиме выхода. Основа — сосед узлов, но не узел круга 17."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid4 as G4  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid14 as G14  # noqa: E402
import cel_grid15 as G15  # noqa: E402
import cel_grid16 as G16  # noqa: E402

FAMILY_RU17 = {"LA": "S3: соседние длины канала (S3x)", "LB": "S4: жёсткий фильтр на вход вместо неполного входа", "LC": "выход по цели прибыли (tpG)", "LD": "S4: веса по бумагам с сигналом (wS50)",
               "LE": "S4: соседние длины канала и периода полосы"}
S4U, S4UX, S3F, S3X, BASES = G16.S4U, G16.S4UX, G16.S3F, G16.S3X, G16.BASES
RANK_TAG = G16.RANK_TAG
TP_G, LA_N, LE_N, LE_P = (0.15, 0.25, 0.40), (40, 45, 55, 60, 75), (40, 60, 75), (30, 50)
B4X = G14.B4X


@dataclass(frozen=True)
class P17(G16.P16):
    """Точка круга 17: точка круга 15–16 (основа `bs`) с правилом круга 17. tp — цель прибыли G (доля; 0 — нет): выход на закрытии бара, где закрытие не ниже цены входа × (1 + G); веса — поле `wm`
    (`Nu` — 1/3 на место, `S50` — капитал делится между бумагами отбора с сигналом, не больше 50 % на бумагу); канал и полоса — поля `a`, `dn`."""
    tp: float = 0.0


def to17(p, **kw):
    """P17 из точки P15 (поля P15 — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G15.P15) if hasattr(p, f.name)}
    d.update(kw)
    return P17(**d)


def derive(p, bs, tp=0.0, wm="Nu"):
    """P17 от точки P15 `p` (с `dv`): добавлена цель `tp` и / или веса `wm`; имя, описание, сложность. Правило ставится перед рангом, как у точек круга 16."""
    nm, ru = p.name[:-3], []
    if tp:
        nm, ru = nm.replace(RANK_TAG, f"+tp{G13.pct(tp)}{RANK_TAG}"), [f"выход по цели прибыли: закрытие бара не ниже цены входа × (1 + {G13.pct(tp)} %); вход после выхода — только по новому сигналу"]
    if wm == "S50":
        nm, ru = nm.replace("top3wNu", "top3wS50"), ru + ["веса по бумагам с сигналом: 1/k, не больше 50 % на бумагу"]
    desc = p.desc.replace("; веса 1/N", "")
    desc = "; ".join(ru + [desc]) if ru else desc
    return to17(p, name=nm + "+dv", base=nm, src=nm, desc=desc, cx=p.cx + len(ru), bs=bs, tp=tp, wm=wm)


def make_s4(fam, mf=(), e5=(100, 0.5), dn=50, xe="", spec=B4X, tp=0.0, wm="Nu"):
    """P17 для S4 на основе S4u (e5 — `mf100e50`, dn — канал `uDN`, xe — `xd`, spec — полоса); основа точки — S4u без `xd` / S4ux с `xd`."""
    p = G15.make15(fam, mf=mf, e5=e5 if not mf else (), dn=dn, xe=xe, spec=spec)
    return derive(p, S4UX if xe else S4U, tp, wm)


def make_s3(fam, n=50, tp=0.0):
    """P17 для S3x (канал N, M = N, `xd`) с целью `tp`; основа — S3x."""
    spec = ("S3", "H1", n, 1, "f0")
    p, stem = G13.make13(spec, fam), G4.stem(*spec)
    nm = f"{stem}+xd+{G15.rank_tag(63, 63, 0, 0)}top3wNu"
    parts = [f"N={n}; M={n}", G15.xe_ru("xd"), f"отбор: топ-3, {G15.rank_ru(63, 0, 0)}; пересмотр: месяц", "веса 1/N", "дивиденд после налога зачислен (dv)"]
    d = {f.name: getattr(p, f.name) for f in fields(G13.P13)}
    d.update(name=nm + "+dv", base=nm, src=nm, desc="; ".join(parts), cx=3, rk=G15.rank_tag(63, 63, 0, 0), rule="+xd")
    q = G15.P15(**d, rw=63, cd=0, dn=0, xe="xd", pu=0, pq=0)
    return derive(q, S3X, tp)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]}, основа узла {имя: основа})."""
    have = set(G16.all_by_name16())
    nodes, nb, new, bs_of = {f: [] for f in FAMILY_RU17}, {}, {}, {}

    def add(p):
        nodes[p.fam].append(p.name)
        bs_of[p.name] = p.bs
        if p.name not in have:
            new.setdefault(p.name, p)
        return p.name

    G14.link(nb, [S3X if n == 50 else add(make_s3("LA", n)) for n in sorted((*LA_N, 50))])                     # LA
    for x in ("", "xd"):                                                                                       # LB
        G14.link(nb, [add(make_s4("LB", mf=(length, "e"), xe=x)) for length in (50, 100, 200)])
    G14.link(nb, [add(make_s4("LC", tp=g)) for g in TP_G])                                                     # LC
    G14.link(nb, [add(make_s3("LC", tp=g)) for g in TP_G])
    for x in ("", "xd"):                                                                                       # LD
        G14.link(nb, [add(make_s4("LD", mf=(100, "e"), xe=x, wm="S50")), add(make_s4("LD", xe=x, wm="S50"))])
    for x, b in (("", S4U), ("xd", S4UX)):                                                                     # LE
        G14.link(nb, [add(make_s4("LE", dn=40, xe=x)), b, add(make_s4("LE", dn=60, xe=x)), add(make_s4("LE", dn=75, xe=x))])
        G14.link(nb, [add(make_s4("LE", xe=x, spec=("S4", "H4", 30, 3, "f0"))), b, add(make_s4("LE", xe=x, spec=("S4", "H4", 50, 3, "f0")))])
    for b in BASES.values():
        nb.pop(b, None)                                                                                        # основа — сосед узлов, но не узел круга 17
    pts = list(new.values())
    bases = {}
    for p in pts:
        q = G13.to_base13(p)
        if q.name not in have:
            bases.setdefault(q.name, q)
    return pts, list(bases.values()), nb, nodes, bs_of


_CACHE = {}


def _get():
    if "b" not in _CACHE:
        _CACHE["b"] = build()
    return _CACHE["b"]


def krug17():
    """Строки круга 17 по номерам: новые точки с `dv`, затем основы без дивидендов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def base_of(name):
    """Основа узла круга 17 (S4u, S4ux, S3x); у основ — None."""
    return _get()[4].get(name)


def all_by_name17():
    """Точки семнадцати кругов по имени; двойники `exd` точек с `dv` круга 17 — в открытии ворот (не в реестре)."""
    out = {**G16.all_by_name16(), **{p.name: p for p in krug17()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


if __name__ == "__main__":
    g = krug17()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G16.all_by_name16()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU17}
    assert cnt == {"LA": 5, "LB": 6, "LC": 6, "LD": 4, "LE": 10}, cnt
    print(len(g), "строк круга 17;", cnt, "новых с dv:", len(dv_points()))
