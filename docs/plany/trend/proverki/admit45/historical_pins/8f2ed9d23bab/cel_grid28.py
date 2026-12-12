"""Т-009, Л60: сетка круга 28 (CEL_KARTOCHKA.md, «Круг 28 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства XA–XC, только S4, от основы S4w; все точки с `dv`; 4 + 2 + 2 = 8 сочетаний. Сетку не менять после просмотра.
Основа S4w = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+ch126a63top3wS50+dv` (круг 26, VA01). Основа без дивидендов — имя без `+dv`, семейство `<XA>0`. Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила считает
`cel_sel25` (P25) с ветками `cel_sel27` (P27: `ch126p33`, `a126`) и `cel_sel28` (P28: `xmK`, `xc`; состояния бумаг — через `cel_sel22.states22`).
XA (Г57): `ch126p33a63top2wS50`, `ch126a126top2wS50`, `ch126p33a126top2wS50`, `ch126p33a126top3wS50` — сочетания правил круга 27 (`ch126p33`, `a126`, `top2`). Соседи — между собой.
XB (Г58): `xmK`, K {4; 5}: имя — метка после стебля, перед `mf100e50` (порядок применения: полоса → `xmK` → фильтр рынка → объединение с каналом). Соседи — между собой.
XC (Г59): `xc` на S4w и на S4w с `top2` (метка там же, где `xmK`). Соседи — между собой.
Основа для условия на долю прибыльных дней — S4w у всех точек (поле `bs`; карточка: «не меньше 0,1 п. п. к S4w»)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid27 as G27  # noqa: E402

FAMILY_RU28 = {"XA": "сочетания: ранг p33, условие a126, два места", "XB": "выход по широкой полосе xmK (K = 4; 5)", "XC": "выход с подтверждением на конце сессии xc"}
S4W, S3H = G27.S4W, G27.S3H
# узлы по порядку номеров: (семейство, вид, аргументы): xa — (вес места hh в ранге: 0 | 33, окно условия a, число мест); xm — K; xc — число мест
NODES = [("XA", "xa", (33, 63, 2)), ("XA", "xa", (0, 126, 2)), ("XA", "xa", (33, 126, 2)), ("XA", "xa", (33, 126, 3)), ("XB", "xm", 4), ("XB", "xm", 5), ("XC", "xc", 3), ("XC", "xc", 2)]
BAND_RU = "p=40; m=3;"


@dataclass(frozen=True)
class P28(G27.P27):
    """Точка круга 28: точка круга 27 с правилом полосы `xmK` (xm — K множителя широкой полосы; 0 — нет) или `xc` (xc = 1: выход по полосе только на последнем баре сессии)."""
    xm: int = 0
    xc: int = 0


def to28(p, **kw):
    """P28 из точки P27 / P26 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G27.P27) if hasattr(p, f.name)}
    d.update(kw)
    return P28(**d)


def make28(fam, kind, arg):
    """Точка круга 28 с `dv`: основа S4w с заменами (xa — ранг / условие / число мест, xm — полоса K, xc — выход на конце сессии, arg у xc — число мест)."""
    w = to28(G27.all_by_name27()[S4W])
    nm, d, kw = S4W[:-3], w.desc, {}
    if kind == "xa":
        pw, la, top = arg
        code = f"ch126{f'p{pw}' if pw else ''}a{la}"
        nm = nm.replace("ch126a63top3", f"{code}top{top}")
        kw.update(pw=pw, la=la, rk=code, opts=G2.opts(top=top, wts="N"))
        d = (G27.make27("WC", "p", pw).desc if pw else d).replace("отбор: топ-3", f"отбор: топ-{top}").replace(G27.ABS_RU, f"проходит при доходности за {la} сес. выше накопленной ставки")
        cx = int(bool(pw)) + int(la != 63) + int(top != 3)
    elif kind == "xm":
        nm = nm.replace("+mf100e50", f"+xm{arg}+mf100e50")
        d = d.replace(BAND_RU, f"{BAND_RU} правило xm{arg}: после разворота полосы m=3 вниз позиция держится, пока полоса p=40, m={arg} на тех же барах направлена вверх; новый вход — только по развороту вверх полосы m=3 (правило — к полосе до объединения с каналом);")
        kw.update(xm=arg)
        cx = 1
    else:
        nm = nm.replace("+mf100e50", "+xc+mf100e50").replace("top3", f"top{arg}")
        d = d.replace(BAND_RU, f"{BAND_RU} правило xc: выход по развороту полосы вниз — только на последнем четырёхчасовом баре сессии, если на нём полоса направлена вниз (правило — к полосе до объединения с каналом);").replace("отбор: топ-3", f"отбор: топ-{arg}")
        kw.update(xc=1, opts=G2.opts(top=arg, wts="N"))
        cx = 1 + int(arg != 3)
    assert nm != S4W[:-3] and d != w.desc, (kind, arg)
    return to28(w, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=w.cx + cx, bs=S4W, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU28}, {}
    for fam, kind, arg in NODES:
        p = make28(fam, kind, arg)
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


def krug28():
    """Строки круга 28 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name28():
    """Точки двадцати восьми кругов по имени; двойники `exd` точек с `dv` круга 28 — в открытии ворот (не в реестре)."""
    out = {**G27.all_by_name27(), **{p.name: p for p in krug28()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug28()
    assert len({p.name for p in g}) == len(g) == 16 and not ({p.name for p in g} & set(G27.all_by_name27()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU28}
    assert cnt == {"XA": 4, "XB": 2, "XC": 2}, cnt
    print(len(g), "строк круга 28;", cnt, "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.o("top"), p.la, p.pw, p.xm, p.xc)
