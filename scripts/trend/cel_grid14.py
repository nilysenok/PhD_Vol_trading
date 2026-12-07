"""Т-009, Л42: сетка круга 14 (CEL_KARTOCHKA.md, «Т-009 … круг 14», объявлена 07.12.2026 до счёта) — семейства HA–HG; все точки с `dv`; 16 + 6 + 4 + 4 + 8 + 4 + 9 = 51 сочетание. Сетку не менять после просмотра.
S3f = `S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv` (закреплённая); S4b = `S4-H4-p40-m3-L-f0+mf100e50+dm63a63top3wNu+dv`, S4c = то же с `mf100e` (основа круга — открытие 64). Основа без дивидендов — имя без `+dv`,
семейство `<HA>0` (для таблиц «рядом»; в кандидаты не идёт). Двойник `exd` — имя с `+exd` (только в открытии ворот).
Имя S4: `S4-H4-p40-m3-L-f0[+mf{L}e|+mf{L}e{F %}][+cd{C}][+uDN{N}]+dm{R}a{A}[wk|bw]top{n}w{Nu|iv63|iv126}+dv`: R — окно ранга, A — окно абсолютного условия, `wk` — пересмотр в первую сессию недели, `bw` — раз в
две недели (ключ периода — пара ISO-недель от 1970), n — число бумаг. HG — точки круга 13 (`cel_grid13.make13`): S3f с выходом по времени `nt{T}g{g %}`. Правила S4 считает `cel_sel14` (P14).
Соседи для K: HA — шаг по A (21 — 63 — 126 — 252) при тех же R и фильтре; HB — шаг по C (5 — 10 — 20); HC — окна 63 и 126 друг для друга; HD — N 50 и 100; HE — шаг по числу бумаг (2 — 3 — 4 — 5) при том же
фильтре (точка с n = 3 — из реестра), точки с пересмотром — друг для друга; HF — шаг по F (25 — 50 — 75) и по L (50 — 100 — 200) от точки `mf100e50`; HG — шаг по T (5 — 10 — 15) при том же g."""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid12 as G12  # noqa: E402
import cel_grid13 as G13  # noqa: E402

FAMILY_RU14 = {"HA": "S4: окно ранга и окно абсолютного условия", "HB": "S4: пауза после убыточного выхода", "HC": "S4: веса мест, обратные волатильности", "HD": "S4: канал Дончиана как второй сигнал",
               "HE": "S4: число бумаг и частота пересмотра отбора", "HF": "S4: доля неполного входа", "HG": "S3: выход по времени из позиции без движения"}
S3_FIXED, B4X = G13.S3_FIXED, G13.B4X
S4B, S4C = "S4-H4-p40-m3-L-f0+mf100e50+dm63a63top3wNu+dv", "S4-H4-p40-m3-L-f0+mf100e+dm63a63top3wNu+dv"
REF14 = S4B                                                       # основа сравнения: открытие 64
PER_TAG, PER_RU = {"M": "", "W": "wk", "B": "bw"}, {"M": "месяц", "W": "первая сессия недели", "B": "раз в две недели"}


@dataclass(frozen=True)
class P14(G13.P13):
    """Точка круга 14 (S4). rw — окно ранга; la (из P13) — окно абсолютного условия; cd — пауза после убыточного выхода (сессий); dn — длина канала Дончиана H1 (второй сигнал); iv (из P11) — окно σ весов;
    per — `M` | `W` | `B` (пересмотр отбора); число мест — `o('top')`; mf / e5 — фильтр рынка (`mf` = (L, 'e'); `e5` = (L, доля неполного входа))."""
    rw: int = 63
    cd: int = 0
    dn: int = 0

    @property
    def wts(self):
        return f"1/σ{self.iv}" if self.iv else G12.WTS_RU[self.wm]


def pct(x):
    return f"{round(100 * x)}"


def make14(fam, mf=(), e5=(), rw=63, la=63, n=3, per="M", cd=0, iv=0, dn=0, dv="dv", spec=B4X):
    """P14 (dv = '' — основа без дивидендов, семейство `<fam>0`). Имя при rw = la = 63, n = 3, `mf100e50` / `mf100e` совпадает с именем точек круга 13 (GD)."""
    strat, tf, a, b, f = spec
    stem = G4.stem(*spec)
    rule = (f"+mf{mf[0]}{mf[1]}" if mf else "") + (f"+mf{e5[0]}e{pct(e5[1])}" if e5 else "") + (f"+cd{cd}" if cd else "") + (f"+uDN{dn}" if dn else "")
    rk = f"dm{rw}a{la}{PER_TAG[per]}"
    nm = f"{stem}{rule}+{rk}top{n}w" + (f"iv{iv}" if iv else "Nu")
    parts = [f"p={a}; m={b}"] + ([f"фильтр на вход: IMOEX прошлой сессии выше SMA {mf[0]}"] if mf else []) + ([f"неполный вход: IMOEX ниже SMA {e5[0]} — вход с весом × {e5[1]}"] if e5 else [])
    parts += ([f"пауза: после выхода с убытком новый вход не раньше чем через {cd} сес."] if cd else []) + ([f"второй сигнал: канал Дончиана H1 N={dn} (вход под тем же фильтром)"] if dn else [])
    parts += [f"отбор: топ-{n}, ранг — доходность за {rw} сес., проходит при доходности за {la} сес. выше накопленной ставки; пересмотр: {PER_RU[per]}", f"веса {'∝ 1/σ за ' + str(iv) + ' сес.' if iv else '1/N'}"]
    parts += ["дивиденд после налога зачислен (dv)"] if dv else []
    cx = 2 + sum(map(bool, (mf, e5, cd, dn, iv, rw != 63 or la != 63, n != 3, per != "M")))
    return P14(name=nm + ("+dv" if dv else ""), strat=strat, fam=fam if dv else fam + "0", base=nm if dv else stem, tf=tf, a=a, b=b, filt="f0", dh=False,
               opts=G2.opts(top=n) if iv else G2.opts(top=n, wts="N"), lm=63, sel="M", per=per, src=nm if dv else "", dv=dv, r9="dv" if dv else "", desc="; ".join(parts), cx=cx, mf=mf, e5=e5,
               wm="Nu", rk=rk, la=la, rule=rule, rw=rw, cd=cd, dn=dn, iv=iv)


def link(nb, names):
    """Соседи по порядку в цепочке names (шаг на один узел)."""
    G2._link(nb, [((i,), n) for i, n in enumerate(names)], [list(range(len(names)))])


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    have = set(G13.all_by_name13())
    nodes, nb, new = {f: [] for f in FAMILY_RU14}, {}, {}

    def add(p):
        nodes[p.fam].append(p.name)
        if p.name not in have:
            new.setdefault(p.name, p)
        return p.name

    flt = {"S4b": {"e5": (100, 0.5)}, "S4c": {"mf": (100, "e")}}
    for f in flt.values():                                                                                      # HA
        for rw in (63, 126):
            link(nb, [add(make14("HA", rw=rw, la=la, **f)) for la in (21, 63, 126, 252)])
    for f in flt.values():                                                                                      # HB
        link(nb, [add(make14("HB", cd=c, **f)) for c in (5, 10, 20)])
    for f in flt.values():                                                                                      # HC
        link(nb, [add(make14("HC", iv=w, **f)) for w in (63, 126)])
    for f in flt.values():                                                                                      # HD
        link(nb, [add(make14("HD", dn=d, **f)) for d in (50, 100)])
    for key, f in flt.items():                                                                                  # HE
        link(nb, [add(make14("HE", n=n, **f)) if n != 3 else (S4B if key == "S4b" else S4C) for n in (2, 3, 4, 5)])
    link(nb, [add(make14("HE", per=p, **flt["S4b"])) for p in ("W", "B")])
    hf = {(100, 0.25): add(make14("HF", e5=(100, 0.25))), (100, 0.75): add(make14("HF", e5=(100, 0.75))), (50, 0.5): add(make14("HF", e5=(50, 0.5))), (200, 0.5): add(make14("HF", e5=(200, 0.5)))}
    for k, n in hf.items():
        link(nb, [n, S4B])
    nts = {(t, g): add(G13.make13(G13.B3X, "HG", nt=(t, g))) for g in (0.02, 0.03, 0.05) for t in (5, 10, 15)}     # HG
    for g in (0.02, 0.03, 0.05):
        link(nb, [nts[(t, g)] for t in (5, 10, 15)])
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


def krug14():
    """Строки круга 14 по номерам: новые точки с `dv`, затем основы без дивидендов."""
    new, bases, _, _ = _get()
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name14():
    """Точки четырнадцати кругов по имени; двойники `exd` точек с `dv` круга 14 — в открытии ворот (не в реестре)."""
    out = {**G13.all_by_name13(), **{p.name: p for p in krug14()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


if __name__ == "__main__":
    g = krug14()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G13.all_by_name13()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU14}
    assert cnt == {"HA": 16, "HB": 6, "HC": 4, "HD": 4, "HE": 8, "HF": 4, "HG": 9}, cnt
    print(len(g), "строк круга 14;", cnt, "новых с dv:", len(dv_points()))
