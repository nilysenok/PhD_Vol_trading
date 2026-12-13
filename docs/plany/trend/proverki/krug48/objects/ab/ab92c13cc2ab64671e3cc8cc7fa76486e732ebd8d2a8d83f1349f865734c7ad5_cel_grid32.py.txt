"""Т-009, Л64: сетка круга 32 (CEL_KARTOCHKA.md, «Круг 32 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4; все точки с `dv`; 2 + 2 + 2 = 6 сочетаний. Сетку не менять после просмотра.
Основа S4x = `S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63top3wS50+dv` (круг 31, открытие 120). Основа без дивидендов — имя без `+dv`, семейство `<B2A>0`. Двойник `exd` — имя с `+exd` (только в открытии ворот).
Правила: `cel_sel32` (P32: `xwK` — ранг без бумаг с наименьшей собственной долей; `hDN50.M` — удержание по каналу M), прочие — `cel_sel25` (P25) с условием `maW` (`cel_sel30`). Семейства карточки BA…BC в реестре уже
заняты ранними кругами, поэтому имена семейств — `B2A`, `B2B`, `B2C` (названо в отчёте).
B2A (BA, Г69): `xwK`, K {3; 5} — из ранга исключаются K бумаг с наименьшей собственной долей прибыльных дней по дням сигнала основы (бумаги с числом таких дней меньше 120 не исключаются). Соседи — между собой.
B2B (BB, Г70): S4x с допуском `ma200` (`…hDN50+ch126a63ma200top3wS50…`); S4x с рангом `hh126` вместо `ch126` (`…hDN50+hh126a63top3wS50…`). Соседи — между собой.
B2C (BC, Г71): `hDN50.M` — вход: длинные полоса и канал N = 50; удержание: длинная полоса или канал N = M; M {100; 200}. Соседи — между собой и S4x.
Основа для условия на долю прибыльных дней — S4w (поле `bs`; карточка: «условие на долю — к S4w»)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid27 as G27  # noqa: E402
import cel_grid30 as G30  # noqa: E402
import cel_grid31 as G31  # noqa: E402

FAMILY_RU32 = {"B2A": "исключение бумаг по собственной прошлой доле (xwK)", "B2B": "допуск ma200 и ранг hh126 на S4x", "B2C": "удержание по более длинному каналу (hDN50.M)"}
S4W, S3H = G31.S4W, G31.S3H
S4X = S4W.replace("uDN50", "hDN50")
# узлы по порядку номеров: (семейство, вид, аргумент): xw — число исключаемых K; ma — допуск maW; hh — ранг hh126; hm — канал удержания M
NODES = [("B2A", "xw", 3), ("B2A", "xw", 5), ("B2B", "ma", 200), ("B2B", "hh", 126), ("B2C", "hm", 100), ("B2C", "hm", 200)]
XW_RU = "; из ранга исключаются {k} бумаг с наименьшей собственной долей прибыльных дней по дням сигнала основы (по прошлую сессию; бумаги с числом таких дней меньше 120 не исключаются)"
HM_RU = ("соединение полосы и канала Дончиана H1 (под тем же фильтром): вход — на баре, где длинные и полоса, и канал N=50; держится, пока длинная полоса или канал N={m}; "
         "после выхода новый вход — снова по полосе и каналу N=50")


@dataclass(frozen=True)
class P32(G30.P30):
    """Точка круга 32: точка круга 30 с `xwK` — xw: число бумаг, исключаемых из ранга по собственной доле (0 — нет), и `hDN50.M` — hm: окно канала удержания M (0 — нет)."""
    xw: int = 0
    hm: int = 0


def to32(p, **kw):
    """P32 из точки P30 / P29 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G30.P30) if hasattr(p, f.name)}
    d.update(kw)
    return P32(**d)


def make32(fam, kind, arg):
    """Точка круга 32 с `dv` на основе S4x: xw — K = arg бумаг исключается; ma — допуск maW (W = arg); hh — ранг hh126; hm — удержание по каналу M = arg."""
    x = to32(G31.all_by_name31()[S4X])
    nm, d, kw = S4X[:-3], x.desc, {}
    if kind == "xw":
        nm, d, kw = nm.replace("+ch126a63", f"+xw{arg}+ch126a63"), d + XW_RU.format(k=arg), {"xw": arg}
    elif kind == "ma":
        nm, d = nm.replace("ch126a63", f"ch126a63ma{arg}"), d.replace(G27.ABS_RU, G27.ABS_RU + f" и закрытие прошлой сессии выше средней дневных закрытий за {arg} сес. по прошлую включительно (`ma{arg}`)")
        kw = {"ma": arg, "rk": f"ch126a63ma{arg}"}
    elif kind == "hh":
        nm, d, kw = nm.replace("ch126a63", "hh126a63"), d.replace(G27.RANK_RU, G25.RANK_RU["hh"].format(n=arg)), {"ch": 0, "hh": arg, "rk": "hh126a63"}
    else:
        nm, d = nm.replace("+hDN50", f"+hDN50.{arg}"), d.replace(G31.RULE_RU["h"].format(n=50), HM_RU.format(m=arg))
        kw = {"hm": arg, "rule": x.rule.replace("+hDN50", f"+hDN50.{arg}")}
    assert nm != S4X[:-3] and d != x.desc, (kind, arg)
    return to32(x, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=x.cx + 1, bs=S4W, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU32}, {}
    for fam, kind, arg in NODES:
        p = make32(fam, kind, arg)
        nodes[fam].append(p.name)
        new.setdefault(p.name, p)
    nb = {n: [x for x in names if x != n] for names in nodes.values() for n in names}      # соседи — между собой в семействе
    nb.update({n: nb[n] + [S4X] for n in nodes["B2C"]})                                      # B2C — и S4x
    pts, bases = list(new.values()), {}
    for p in pts:
        q = G13.to_base13(p)
        bases.setdefault(q.name, q)
    return pts, list(bases.values()), nb, nodes


_CACHE = {}


def _get():
    if "b" not in _CACHE:
        _CACHE["b"] = build()
    return _CACHE["b"]


def krug32():
    """Строки круга 32 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name32():
    """Точки тридцати двух кругов по имени; двойники `exd` точек с `dv` круга 32 — в открытии ворот (не в реестре)."""
    out = {**G31.all_by_name31(), **{p.name: p for p in krug32()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug32()
    assert len({p.name for p in g}) == len(g) == 12 and not ({p.name for p in g} & set(G31.all_by_name31()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU32}
    assert cnt == {"B2A": 2, "B2B": 2, "B2C": 2}, cnt
    print(len(g), "строк круга 32;", cnt, "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.o("top"), p.wm, p.ma, p.ch, p.hh, p.xw, p.hm, p.dn, p.ag)
