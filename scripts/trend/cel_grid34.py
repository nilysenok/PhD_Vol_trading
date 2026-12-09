"""Т-009, Л66: сетка круга 34 (CEL_KARTOCHKA.md, «Круг 34 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4; все точки с `dv`; 2 + 2 + 2 = 6 сочетаний. Сетку не менять после просмотра.
Основа S4x = `S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63top3wS50+dv` (круг 31, открытие 120); S4w = то же с `uDN50` (открытие 112). Основа без дивидендов — имя без `+dv`, семейство `<D4A>0`.
Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила: `cel_sel34` (P34: `rs` — полоса на дневных барах отношения к индексу; `wkR` — недельная проверка на выбывание; `ncC` — запрет сажать связанную бумагу), ранг, места,
веса — `cel_sel25`. Семейства карточки DA…DC в реестре уже заняты ранними кругами, поэтому имена семейств — `D4A`, `D4B`, `D4C` (названо в отчёте).
D4A (DA, Г75): `S4-Dh-pP-m3-L-f0+rs+mf100e50+hDN50+ch126a63top3wS50+dv`, P {10; 20}. Соседи — между собой.
D4B (DB, Г76): `wkR` на S4x, R {5; 8} (имя — `…+hDN50+wkR+ch126a63…`). Соседи — между собой.
D4C (DC, Г77): `ncC` на S4x, C {0,6; 0,7} (имя — `…+hDN50+nc60+ch126a63…`, `nc70`). Соседи — между собой.
Основа для условия на долю прибыльных дней — S4w (поле `bs`); дополнительно карточка требует доли не ниже S4x (проверяется в `cel_doc34`)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid33 as G33  # noqa: E402

FAMILY_RU34 = {"D4A": "полоса на дневных барах отношения к индексу (rs)", "D4B": "недельная проверка на выбывание (wkR)", "D4C": "запрет сажать связанную бумагу (ncC)"}
S4W, S3H, S4X = G33.S4W, G33.S3H, G33.S4X
NODES = [("D4A", "rs", 10), ("D4A", "rs", 20), ("D4B", "wk", 5), ("D4B", "wk", 8), ("D4C", "nc", 60), ("D4C", "nc", 70)]       # (семейство, вид, аргумент: P | R | C × 100)
RS_RU = ("p={p}; m=3; полоса Supertrend на дневных барах (из часовых) ОТНОШЕНИЯ: максимум, минимум, закрытие бумаги за день / закрытие IMOEX того же дня (`rs`; нет закрытия индекса — последнее известное); "
         "состояние дня — по закрытым дням; канал Дончиана — по цене бумаги (часовые бары),")
WK_RU = ("недельная проверка `wk{r}`: в первую сессию каждой календарной недели (кроме первой сессии месяца) бумага на месте теряет его, если её место в ранге ch126 среди всех бумаг по прошлую сессию "
         "ниже {r}-го; место пустует до пересмотра месяца")
NC_RU = ("запрет связанных `nc{c}`: на пересмотре бумаги, прошедшие a63, по порядку ранга; бумага сажается, если корреляция её дневных доходностей за 126 сессий по прошлую включительно с каждой посаженной не выше "
         "0,{c}; иначе пропускается; мест три, подходящих меньше — места пустуют")


@dataclass(frozen=True)
class P34(G33.P33):
    """Точка круга 34: точка круга 33 с `rs` (1 — полоса на барах отношения к индексу), `wk` — R недельной проверки (0 — нет), `nc` — порог связанности C × 100 (0 — нет)."""
    rs: int = 0
    wk: int = 0
    nc: int = 0


def to34(p, **kw):
    """P34 из точки P33 / P32 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G33.P33) if hasattr(p, f.name)}
    d.update(kw)
    return P34(**d)


def make34(fam, kind, arg):
    """Точка круга 34 с `dv` на основе S4x: rs — дневная полоса (P = arg) на барах отношения; wk — недельная проверка R = arg; nc — запрет связанных, C = arg / 100."""
    x = to34(G33.all_by_name33()[S4X])
    nm, d, kw = S4X[:-3], x.desc, {}
    if kind == "rs":
        nm, d = nm.replace("S4-H4-p40-m3", f"S4-Dh-p{arg}-m3").replace("-f0+mf100e50", "-f0+rs+mf100e50"), d.replace("p=40; m=3;", RS_RU.format(p=arg), 1)
        kw = {"tf": "D", "a": arg, "b": 3, "dh": True, "rs": 1}
    else:
        nm, d = nm.replace("+ch126a63", f"+{kind}{arg}+ch126a63"), d.replace("; отбор:", "; " + (WK_RU.format(r=arg) if kind == "wk" else NC_RU.format(c=arg)) + "; отбор:", 1)
        kw = {kind: arg}
    assert nm != S4X[:-3] and d != x.desc, (kind, arg)
    return to34(x, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=x.cx + 1 + (kind == "rs"), bs=S4W, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU34}, {}
    for fam, kind, arg in NODES:
        p = make34(fam, kind, arg)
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


def krug34():
    """Строки круга 34 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name34():
    """Точки тридцати четырёх кругов по имени; двойники `exd` точек с `dv` круга 34 — в открытии ворот (не в реестре)."""
    out = {**G33.all_by_name33(), **{p.name: p for p in krug34()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug34()
    assert len({p.name for p in g}) == len(g) == 12 and not ({p.name for p in g} & set(G33.all_by_name33()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU34}
    assert cnt == {"D4A": 2, "D4B": 2, "D4C": 2}, cnt
    print(len(g), "строк круга 34;", cnt, "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.tf, p.a, p.b, p.rs, p.wk, p.nc, p.ag, p.dn, p.base)
