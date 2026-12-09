"""Т-009, Л68: сетка круга 35 (CEL_KARTOCHKA.md, «Круг 35 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4; все точки с `dv`; 2 + 2 + 2 = 6 сочетаний. Сетку не менять после просмотра.
Основы: S4x = `S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63top3wS50+dv` (круг 31, открытие 120); S4r = `S4-Dh-p20-m3-L-f0+rs+mf100e50+hDN50+ch126a63top3wS50+dv` (круг 34); S4w = S4x с `uDN50` (открытие 112).
Основа без дивидендов — имя без `+dv`, семейство `<E5A>0`. Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила: `cel_sel35` (P35: `bx` — полоса отношения не длинная при индексе ниже средней;
`rsaP` — две полосы Supertrend: цены (вход и удержание) и отношения (только вход); `cr126` — ранг по отношению к индексу), места, веса — `cel_sel25`. Семейства карточки EA…EC в реестре уже заняты ранними
кругами, поэтому имена семейств — `E5A`, `E5B`, `E5C`.
E5A (EA, Г78): `bx` на S4r, P {20; 10} (имя — `S4-Dh-pP-m3-L-f0+rs+bx+mf100e50+hDN50+ch126a63…`). Соседи — между собой.
E5B (EB, Г79): `rsaP` на S4x без канала (имя — `S4-H4-p40-m3-L-f0+rsaP+mf100e50+ch126a63…`), P {20; 10}. Соседи — между собой.
E5C (EC, Г80): `cr126` вместо `ch126` на S4x и на S4r (имя — `…+hDN50+cr126a63top3wS50+dv`). Соседи — между собой.
Основа для условия на долю прибыльных дней — S4w (поле `bs`); дополнительно карточка требует доли не ниже S4x (проверяется в `cel_doc35`)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid34 as G34  # noqa: E402

FAMILY_RU35 = {"E5A": "полоса отношения не длинная при индексе ниже средней (bx)", "E5B": "две полосы: цены и отношения (rsaP)", "E5C": "ранг по отношению к индексу (cr126)"}
S4W, S3H, S4X = G34.S4W, G34.S3H, G34.S4X
S4R = G34.family_nodes("D4A")[1]
# узлы по порядку номеров: (семейство, вид, аргумент): bx — основа (S4r с P = 20 | 10); rsa — P полосы отношения; cr — основа ранга (S4x | S4r)
NODES = [("E5A", "bx", G34.family_nodes("D4A")[1]), ("E5A", "bx", G34.family_nodes("D4A")[0]), ("E5B", "rsa", 20), ("E5B", "rsa", 10), ("E5C", "cr", S4X), ("E5C", "cr", S4R)]
BX_RU = ("на барах сессии, перед которой закрытие IMOEX ниже его средней за 100 сессий (по прошлую сессию включительно; тот же признак рынка, что у `mf100e50`), состояние полосы отношения считается НЕ "
         "длинным (для входа и удержания; позиция — только пока длинный канал цены);")
RSA_RU = ("соединение двух полос Supertrend: вход — на баре, где длинные и полоса цены (H4, p=40, m=3), и дневная полоса отношения цены к IMOEX (p={p}, m=3; состояние по прошлую сессию включительно); "
          "удержание — пока длинная полоса цены; после выхода новый вход — снова по обеим; канала Дончиана нет")
CR_RU = ("ранг — среднее перцентильных мест по дневному ряду «закрытие бумаги / закрытие IMOEX» (по прошлую сессию): близости к максимуму за 126 сес. и доходности за 63 сес.; "
         "условие a63 — по цене бумаги, как у основы")


@dataclass(frozen=True)
class P35(G34.P34):
    """Точка круга 35: точка круга 34 с `bx` (1 — полоса отношения гасится при индексе ниже средней за 100 сессий), `rsa` — P дневной полосы отношения в паре с полосой цены (0 — нет), `cq` (1 — ранг по отношению к индексу)."""
    bx: int = 0
    rsa: int = 0
    cq: int = 0


def to35(p, **kw):
    """P35 из точки P34 / P33 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G34.P34) if hasattr(p, f.name)}
    d.update(kw)
    return P35(**d)


def make35(fam, kind, arg):
    """Точка круга 35 с `dv`: bx — S4r (arg — её имя) с `bx`; rsa — S4x без канала с полосой отношения P = arg; cr — основа arg (S4x | S4r) с рангом по отношению."""
    src = S4X if kind == "rsa" else arg
    x = to35(G34.all_by_name34()[src])
    nm, d, kw = src[:-3], x.desc, {}
    if kind == "bx":
        nm, d, kw = nm.replace("+rs+mf100e50", "+rs+bx+mf100e50"), d.replace("состояние дня — по закрытым дням;", "состояние дня — по закрытым дням; " + BX_RU, 1), {"bx": 1}
    elif kind == "rsa":
        nm, d = nm.replace("-f0+mf100e50+hDN50+ch126a63", f"-f0+rsa{arg}+mf100e50+ch126a63"), d.split("соединение полосы и канала")[0] + RSA_RU.format(p=arg) + "; отбор:" + d.split("; отбор:", 1)[1]
        kw = {"rsa": arg, "ag": "", "dn": 0, "rule": "+mf100e50"}
    else:
        nm, d, kw = nm.replace("+ch126a63", "+cr126a63"), d.replace("; отбор:", "; " + CR_RU + "; отбор:", 1), {"cq": 1, "rk": "cr126a63"}
    assert nm != src[:-3] and d != x.desc, (kind, arg)
    return to35(x, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=x.cx + (kind != "rsa"), bs=S4W, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU35}, {}
    for fam, kind, arg in NODES:
        p = make35(fam, kind, arg)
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


def krug35():
    """Строки круга 35 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name35():
    """Точки тридцати пяти кругов по имени; двойники `exd` точек с `dv` круга 35 — в открытии ворот (не в реестре)."""
    out = {**G34.all_by_name34(), **{p.name: p for p in krug35()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug35()
    assert len({p.name for p in g}) == len(g) == 12 and not ({p.name for p in g} & set(G34.all_by_name34()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU35}
    assert cnt == {"E5A": 2, "E5B": 2, "E5C": 2}, cnt
    print(len(g), "строк круга 35;", cnt, "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.tf, p.a, p.b, p.rs, p.bx, p.rsa, p.cq, p.ag, p.dn, p.base)
