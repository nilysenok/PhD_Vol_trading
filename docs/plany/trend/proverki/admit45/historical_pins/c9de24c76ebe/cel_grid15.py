"""Т-009, Л43: сетка круга 15 (CEL_KARTOCHKA.md, «Круг 15 — сетка разработки», объявлена 07.12.2026 до счёта) — семейства JA–JE; все точки с `dv`; 6 + 9 + 4 + 8 + 6 = 33 сочетания. Сетку не менять после просмотра.
S3f = `S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv` (закреплённая); S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv` (основа круга — открытие 71). Основа без дивидендов — имя без `+dv`,
семейство `<JA>0` (для таблиц «рядом»; в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот).
Имя S4: `S4-H4-p40-m{m}-L-f0[+mf{L}e|+mf{L}e{F %}]+uDN{N}[+xd|+ed]+<ранг>top3wNu+dv`; S3: `S3-H1-N50-M{N|75|100}-L-f0[+xd]+<ранг>top3wNu+dv`. Ранг: `dm63a63` (двойной моментум круга 13),
`dm63a63p{Q}` (то же и доля растущих дней за 63 сессии не ниже Q %), `pu{W}a63` (ранг по доле растущих дней за W сессий, условие абсолютного моментума за 63 сессии). `xd` — выход только на последнем баре
сессии; `ed` — и вход, и выход только на последнем баре сессии. Правила считает `cel_sel15` (P15); S3 с каналом выхода M 75 / 100 — точки круга 13 (`cel_grid13.make13`, mx).
Соседи для K: JA — шаг по L (50 — 100 — 200) при том же режиме (`e`, `e50`) и шаг по доле неполного входа (0 — 25 — 50 %) при L = 100 (узлы `mf100e`, `mf100e25`, S4u); JB — шаг по N (50 — 100 — 200) и по m (3 — 4 — 5);
JC — `xd` и `ed` друг для друга (при одном фильтре); JD — W 63 — 126, Q 50 — 53 (при одном фильтре); JE — Q 50 — 53; M 50 (S3f) — 75 — 100; у `pu63`, `xd` K_k = мера точки."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid14 as G14  # noqa: E402

FAMILY_RU15 = {"JA": "S4: фильтр рынка на вход (длина средней, доля неполного входа)", "JB": "S4: реже выход (длина канала, множитель полосы)", "JC": "S4: решение о выходе / входе раз в день",
               "JD": "S4: доля растущих дней (ранг и условие)", "JE": "S3: доля растущих дней, выход раз в день, канал выхода"}
S3_FIXED, B4X, B3X, S4U = G14.S3_FIXED, G14.B4X, G13.B3X, "S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv"
REF15 = S4U                                                       # основа сравнения S4: открытие 71
PQ_WIN = 63                                                       # окно доли растущих дней в условии `pQ`


@dataclass(frozen=True)
class P15(G14.P14):
    """Точка круга 15. xe — `xd` | `ed` | '' (выход / вход и выход только на последнем баре сессии); pu — окно ранга по доле растущих дней (0 — ранг по доходности); pq — порог Q (%) доли растущих дней за 63 сессии (0 — нет);
    остальное — как P14 (S4: mf / e5 — фильтр рынка, dn — канал H1 как второй сигнал) и P13 (S3)."""
    xe: str = ""
    pu: int = 0
    pq: int = 0


def rank_tag(rw, la, pu, pq):
    return f"pu{pu}a{la}" if pu else f"dm{rw}a{la}" + (f"p{pq}" if pq else "")


def rank_ru(la, pu, pq):
    r = (f"ранг — доля растущих дней за {pu} сес." if pu else "ранг — доходность за 63 сес.") + f"; проходит при доходности за {la} сес. выше накопленной ставки"
    return r + (f" и доле растущих дней за {PQ_WIN} сес. не ниже {pq} %" if pq else "")


def xe_ru(xe):
    return {"xd": "выход исполняется только на последнем баре сессии (вход как раньше)", "ed": "вход и выход только на последнем баре сессии"}[xe]


def make15(fam, mf=(), e5=(), dn=50, xe="", pu=0, pq=0, dv="dv", spec=B4X):
    """P15 для S4 (dv = '' — основа без дивидендов, семейство `<fam>0`). Имя при xe = pu = pq = 0 совпадает с именем точки круга 14 (HD)."""
    strat, tf, a, b, f = spec
    stem = G4.stem(*spec)
    rule = (f"+mf{mf[0]}{mf[1]}" if mf else "") + (f"+mf{e5[0]}e{G14.pct(e5[1])}" if e5 else "") + (f"+uDN{dn}" if dn else "") + (f"+{xe}" if xe else "")
    nm = f"{stem}{rule}+{rank_tag(63, 63, pu, pq)}top3wNu"
    parts = [f"p={a}; m={b}"] + ([f"фильтр на вход: IMOEX прошлой сессии выше SMA {mf[0]}"] if mf else []) + ([f"неполный вход: IMOEX ниже SMA {e5[0]} — вход с весом × {e5[1]}"] if e5 else [])
    parts += ([f"второй сигнал: канал Дончиана H1 N={dn} (вход под тем же фильтром)"] if dn else []) + ([xe_ru(xe)] if xe else [])
    parts += [f"отбор: топ-3, {rank_ru(63, pu, pq)}; пересмотр: месяц", "веса 1/N"] + (["дивиденд после налога зачислен (dv)"] if dv else [])
    cx = 2 + sum(map(bool, (mf, e5, dn, xe, pu, pq)))
    return P15(name=nm + ("+dv" if dv else ""), strat=strat, fam=fam if dv else fam + "0", base=nm if dv else stem, tf=tf, a=a, b=b, filt="f0", dh=False, opts=G2.opts(top=3, wts="N"), lm=63, sel="M",
               per="M", src=nm if dv else "", dv=dv, r9="dv" if dv else "", desc="; ".join(parts), cx=cx, mf=mf, e5=e5, wm="Nu", rk=rank_tag(63, 63, pu, pq), la=63, rule=rule, rw=63, cd=0, dn=dn, xe=xe, pu=pu, pq=pq)


def make15_s3(fam, xe="", pu=0, pq=0, dv="dv"):
    """P15 для S3 (S3f с правилом: `xd`, ранг по доле растущих дней `pu`, условие `pq`); остальное — точка круга 13 (`make13`)."""
    p = G13.make13(B3X, fam, dv=dv)
    stem = G4.stem(*B3X)
    nm = f"{stem}{'+' + xe if xe else ''}+{rank_tag(63, 63, pu, pq)}top3wNu"
    parts = ["N=50; M=50"] + ([xe_ru(xe)] if xe else []) + [f"отбор: топ-3, {rank_ru(63, pu, pq)}; пересмотр: месяц", "веса 1/N"] + (["дивиденд после налога зачислен (dv)"] if dv else [])
    d = {f.name: getattr(p, f.name) for f in fields(G13.P13)}
    d.update(name=nm + ("+dv" if dv else ""), base=nm if dv else stem, src=nm if dv else "", desc="; ".join(parts), cx=2 + sum(map(bool, (xe, pu, pq))), rk=rank_tag(63, 63, pu, pq), rule=f"+{xe}" if xe else "")
    return P15(**d, rw=63, cd=0, dn=0, xe=xe, pu=pu, pq=pq)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    have = set(G14.all_by_name14())
    nodes, nb, new = {f: [] for f in FAMILY_RU15}, {}, {}

    def add(p):
        nodes[p.fam].append(p.name)
        if p.name not in have:
            new.setdefault(p.name, p)
        return p.name

    ja = {"mf100e": {"mf": (100, "e")}, "mf50e": {"mf": (50, "e")}, "mf200e": {"mf": (200, "e")}, "mf100e25": {"e5": (100, 0.25)}, "mf50e50": {"e5": (50, 0.5)}, "mf200e50": {"e5": (200, 0.5)}}
    n = {k: add(make15("JA", **v)) for k, v in ja.items()}                                                   # JA
    G14.link(nb, [n["mf50e"], n["mf100e"], n["mf200e"]])
    G14.link(nb, [n["mf50e50"], S4U, n["mf200e50"]])
    G14.link(nb, [n["mf100e"], n["mf100e25"], S4U])
    nb.pop(S4U)                                                                                              # S4u — сосед узлов JA, но не узел JA: её соседи — только по решётке JB
    items = [((d, m), add(make15("JB", e5=(100, 0.5), dn=d, spec=("S4", "H4", 40, m, "f0")))) for d in (50, 100, 200) for m in (3, 4, 5)]       # JB
    G2._link(nb, items, [[50, 100, 200], [3, 4, 5]])
    flt = ({"e5": (100, 0.5)}, {"mf": (100, "e")})
    for f in flt:                                                                                            # JC
        G14.link(nb, [add(make15("JC", xe=x, **f)) for x in ("xd", "ed")])
    for f in flt:                                                                                            # JD
        G14.link(nb, [add(make15("JD", pu=w, **f)) for w in (63, 126)])
        G14.link(nb, [add(make15("JD", pq=q, **f)) for q in (50, 53)])
    G14.link(nb, [add(make15_s3("JE", pq=q)) for q in (50, 53)])                                             # JE
    add(make15_s3("JE", pu=63))
    add(make15_s3("JE", xe="xd"))
    G14.link(nb, [S3_FIXED] + [add(G13.make13(B3X, "JE", mx=m)) for m in (75, 100)])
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


def krug15():
    """Строки круга 15 по номерам: новые точки с `dv`, затем основы без дивидендов."""
    new, bases, _, _ = _get()
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name15():
    """Точки пятнадцати кругов по имени; двойники `exd` точек с `dv` круга 15 — в открытии ворот (не в реестре)."""
    out = {**G14.all_by_name14(), **{p.name: p for p in krug15()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


if __name__ == "__main__":
    g = krug15()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G14.all_by_name14()))
    assert make15("JA", e5=(100, 0.5)).name == S4U and make15_s3("JE").name == S3_FIXED
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU15}
    assert cnt == {"JA": 6, "JB": 9, "JC": 4, "JD": 8, "JE": 6}, cnt
    print(len(g), "строк круга 15;", cnt, "новых с dv:", len(dv_points()))
