"""Т-009, Л65: сетка круга 33 (CEL_KARTOCHKA.md, «Круг 33 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4; все точки с `dv`; 3 + 2 + 2 = 7 сочетаний. Сетку не менять после просмотра.
Основа S4x = `S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63top3wS50+dv` (круг 31, открытие 120); S4w = то же с `uDN50` (открытие 112). Основа без дивидендов — имя без `+dv`, семейство `<C3A>0`.
Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила: `cel_sel33` (P33: `ec` — вход только по состоянию на последнем баре сессии; `agK` — место даёт позицию после выдержки K сессий; полоса на дневных
барах — обычная точка `Dh` с каналом H1), ранг, места, веса — `cel_sel25`. Семейства карточки CA…CC в реестре уже заняты ранними кругами, поэтому имена семейств — `C3A`, `C3B`, `C3C` (названо в отчёте).
C3A (CA, Г72): `S4-Dh-pP-mM-L-f0` + хвост S4x `+mf100e50+hDN50+ch126a63top3wS50+dv`, (P; M) — (10; 3), (10; 4), (20; 3). Соседи — между собой.
C3B (CB, Г73): `ec` на S4x и на S4w (имя — `…-f0+ec+mf100e50+…`). Соседи — между собой.
C3C (CC, Г74): `agK` на S4x, K {5; 10} (имя — `…+hDN50+agK+ch126a63…`). Соседи — между собой.
Основа для условия на долю прибыльных дней — S4w (поле `bs`); дополнительно карточка требует доли не ниже S4x (проверяется в `cel_doc33`)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid31 as G31  # noqa: E402
import cel_grid32 as G32  # noqa: E402

FAMILY_RU33 = {"C3A": "полоса на дневных барах (Dh)", "C3B": "вход только по состоянию на последнем баре сессии (ec)", "C3C": "выдержка длинного состояния K сессий (agK)"}
S4W, S3H, S4X = G32.S4W, G32.S3H, G32.S4X
# узлы по порядку номеров: (семейство, вид, аргумент): dh — (p, m) дневной полосы; ec — основа сигнала; ag — выдержка K сессий
NODES = [("C3A", "dh", (10, 3)), ("C3A", "dh", (10, 4)), ("C3A", "dh", (20, 3)), ("C3B", "ec", S4X), ("C3B", "ec", S4W), ("C3C", "ag", 5), ("C3C", "ag", 10)]
DH_RU = "p={p}; m={m}; полоса Supertrend на дневных барах из часовых (`Dh`; канал Дончиана — часовые бары, как у S4x);"
EC_RU = ("ec: новая позиция по сигналу открывается, только если условие входа основы выполнено на последнем четырёхчасовом баре сессии (исполнение — первым баром следующей сессии); "
         "входы внутри сессии не исполняются; выход — как у основы;")
AG_RU = ("место бумаги даёт позицию, только пока длинное состояние сигнала основы (под тем же фильтром рынка) длится не меньше {k} полных сессий по прошлую включительно "
         "(длинное на последнем баре каждой из {k} прошлых сессий); место не заменяется")


@dataclass(frozen=True)
class P33(G32.P32):
    """Точка круга 33: точка круга 32 с `ec` (1 — вход только по состоянию на последнем баре сессии) и `agK` — agk: выдержка в сессиях (0 — нет)."""
    ec: int = 0
    agk: int = 0


def to33(p, **kw):
    """P33 из точки P32 / P31 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G32.P32) if hasattr(p, f.name)}
    d.update(kw)
    return P33(**d)


def make33(fam, kind, arg):
    """Точка круга 33 с `dv`: dh — S4x с полосой на дневных барах (arg = (p, m)); ec — основа arg (S4x | S4w) с `ec`; ag — S4x с выдержкой K = arg."""
    src = arg if kind == "ec" else S4X
    x = to33(G32.all_by_name32()[src])
    nm, d, kw = src[:-3], x.desc, {}
    if kind == "dh":
        p, m = arg
        nm, d = nm.replace("S4-H4-p40-m3", f"S4-Dh-p{p}-m{m}"), d.replace("p=40; m=3;", DH_RU.format(p=p, m=m), 1)
        kw = {"tf": "D", "a": p, "b": m, "dh": True}
    elif kind == "ec":
        nm, d, kw = nm.replace("-f0+mf100e50", "-f0+ec+mf100e50"), d.replace("p=40; m=3;", f"p=40; m=3; {EC_RU}", 1), {"ec": 1}
    else:
        nm, d, kw = nm.replace("+ch126a63", f"+ag{arg}+ch126a63"), d.replace("; отбор:", "; " + AG_RU.format(k=arg) + "; отбор:", 1), {"agk": arg}
    assert nm != src[:-3] and d != x.desc, (kind, arg)
    return to33(x, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=x.cx + 1, bs=S4W, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU33}, {}
    for fam, kind, arg in NODES:
        p = make33(fam, kind, arg)
        nodes[fam].append(p.name)
        new.setdefault(p.name, p)
    nb = {n: [x for x in names if x != n] for names in nodes.values() for n in names}      # соседи — между собой в семействе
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


def krug33():
    """Строки круга 33 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name33():
    """Точки тридцати трёх кругов по имени; двойники `exd` точек с `dv` круга 33 — в открытии ворот (не в реестре)."""
    out = {**G32.all_by_name32(), **{p.name: p for p in krug33()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug33()
    assert len({p.name for p in g}) == len(g) == 14 and not ({p.name for p in g} & set(G31.all_by_name31())) and not ({p.name for p in g} & set(G32.all_by_name32()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU33}
    assert cnt == {"C3A": 3, "C3B": 2, "C3C": 2}, cnt
    print(len(g), "строк круга 33;", cnt, "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.tf, p.a, p.b, p.ec, p.agk, p.ag, p.dn, p.base)
