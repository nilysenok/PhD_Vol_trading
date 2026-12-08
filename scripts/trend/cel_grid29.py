"""Т-009, Л61: сетка круга 29 (CEL_KARTOCHKA.md, «Круг 29 — сетка разработки», объявлена 08.12.2026 до счёта) — семейства YA–YC, только S4, от основы S4w; все точки с `dv`; 2 + 2 + 2 = 6 сочетаний. Сетку не менять после просмотра.
Основа S4w = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+ch126a63top3wS50+dv` (круг 26, VA01). Основа без дивидендов — имя без `+dv`, семейство `<YA>0`. Двойник `exd` — имя с `+exd` (только в открытии ворот).
Правила считает `cel_sel25` (P25) с ветками `cel_sel29` (P29: `chE`, `da`); основа на часовых барах — состояния `cel_run4.states` на барах точки (tf H1).
YA (Г60): `chE` — ранг: среднее трёх мест `ch63.63`, `ch126.63`, `ch189.63`; веса {`wS50`; `wNu`}. Имя — `chEa63` вместо `ch126a63`. Соседи — между собой.
YB (Г61): `da` — бумаги с объявленным дивидендом (дата объявления ≤ прошлой сессии, день отсечки позже даты пересмотра) — в ранге впереди остальных, внутри групп порядок по `ch126`; веса {`wS50`; `wNu`}. Метка `+da` в имени —
  после стебля, перед `mf100e50` (порядок: состояние → фильтр рынка → канал; сама метка относится к отбору). Соседи — между собой.
YC (Г62): основа на часовых барах — `S4-H1-p160-m3-L-f0` и `S4-H1-p120-m3-L-f0` с тем же хвостом (`+mf100e50+uDN50+ch126a63top3wS50+dv`): полоса Supertrend на часовых барах, p = 160 (тот же горизонт, что p = 40 на четырёхчасовых)
  и 120; фильтр рынка, канал, ранг и веса — как у S4w. Соседи — между собой.
Основа для условия на долю прибыльных дней — S4w у всех точек (поле `bs`; карточка: «не меньше 0,1 п. п. к S4w»)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid27 as G27  # noqa: E402
import cel_grid28 as G28  # noqa: E402

FAMILY_RU29 = {"YA": "ранг: среднее трёх окон (chE)", "YB": "преимущество бумаге с объявленным дивидендом (da)", "YC": "полоса на часовых барах (p160, p120)"}
S4W, S3H = G28.S4W, G28.S3H
# узлы по порядку номеров: (семейство, вид, аргумент): ce / da — веса (S50 | Nu); h1 — период полосы на часовых барах
NODES = [("YA", "ce", "S50"), ("YA", "ce", "Nu"), ("YB", "da", "S50"), ("YB", "da", "Nu"), ("YC", "h1", 160), ("YC", "h1", 120)]
RANK_E_RU = ("ранг — среднее трёх мест: `ch63.63`, `ch126.63`, `ch189.63` (каждое — среднее перцентильных мест близости к максимуму за A сес. и доходности за 63 сес.; в ранге только бумаги, у которых есть "
             "все три значения)")
DA_RU = "; бумаги с объявленным дивидендом (дата объявления не позже прошлой сессии, день отсечки позже даты пересмотра) — в ранге впереди остальных, внутри групп порядок по ch126"


@dataclass(frozen=True)
class P29(G28.P28):
    """Точка круга 29: точка круга 28 с рангом `chE` (ce = 1) и преимуществом бумаге с объявленным дивидендом (da = 1)."""
    ce: int = 0
    da: int = 0


def to29(p, **kw):
    """P29 из точки P28 / P27 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G28.P28) if hasattr(p, f.name)}
    d.update(kw)
    return P29(**d)


def make29(fam, kind, arg):
    """Точка круга 29 с `dv`: основа S4w с заменами (ce — ранг `chE`, da — метка `da`, h1 — основа на часовых барах; arg у ce / da — веса S50 | Nu, у h1 — период p)."""
    w = to29(G28.all_by_name28()[S4W])
    nm, d, kw, cx = S4W[:-3], w.desc, {}, w.cx + 1
    if kind == "ce":
        nm, d, kw = nm.replace("ch126a63", "chEa63"), d.replace(G27.RANK_RU, RANK_E_RU), {"ce": 1, "rk": "chEa63"}
    elif kind == "da":
        nm, d, kw = nm.replace("+mf100e50", "+da+mf100e50"), d.replace(G27.RANK_RU, G27.RANK_RU + DA_RU), {"da": 1}
    else:
        nm, d = nm.replace("S4-H4-p40", f"S4-H1-p{arg}"), d.replace("p=40; m=3;", f"p={arg}; m=3; часовые бары;")
        kw = {"tf": "H1", "a": arg}
    if kind != "h1" and arg == "Nu":
        nm, d, kw["wm"], cx = nm.replace("top3wS50", "top3wNu"), d.replace(G25.WS50_RU, "; веса 1/N"), "Nu", cx - 1
    assert nm != S4W[:-3] and d != w.desc and nm.endswith(("wS50", "wNu")), (kind, arg)
    return to29(w, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=cx, bs=S4W, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU29}, {}
    for fam, kind, arg in NODES:
        p = make29(fam, kind, arg)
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


def krug29():
    """Строки круга 29 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name29():
    """Точки двадцати девяти кругов по имени; двойники `exd` точек с `dv` круга 29 — в открытии ворот (не в реестре)."""
    out = {**G28.all_by_name28(), **{p.name: p for p in krug29()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug29()
    assert len({p.name for p in g}) == len(g) == 12 and not ({p.name for p in g} & set(G28.all_by_name28()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU29}
    assert cnt == {"YA": 2, "YB": 2, "YC": 2}, cnt
    print(len(g), "строк круга 29;", cnt, "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.o("top"), p.wm, p.ce, p.da, p.tf, p.a)
