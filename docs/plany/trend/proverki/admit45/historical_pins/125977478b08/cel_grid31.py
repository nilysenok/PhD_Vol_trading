"""Т-009, Л63: сетка круга 31 (CEL_KARTOCHKA.md, «Круг 31 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4; все точки с `dv`. Сетку не менять после просмотра.
Основа S4w = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+ch126a63top3wS50+dv` (круг 26, VA01); меняется только правило соединения полосы и канала на месте `uDN50`; ранг, отбор и веса — `ch126a63top3wS50`.
Основа без дивидендов — имя без `+dv`, семейство `<A1A>0`. Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила состояний — `cel_sel31` (ветка `ag` в `cel_sel22.states22`), точки — `cel_sel25` (P25).
Семейства карточки AA…AC в реестре уже заняты кругом 6, поэтому имена семейств — `A1A`, `A1B`, `A1C` (назван в отчёте).
A1A (AA, Г66): `eDNn` — вход, когда длинные и полоса, и канал; держится, пока длинный канал; N {50; 100} = 2. Соседи — между собой.
A1B (AB, Г67): `hDNn` — вход, когда длинные оба; держится, пока длинный хотя бы один; N {50; 100} = 2. Соседи — между собой.
A1C (AC, Г68): `kDN50` — ОСТАНОВКА до счёта: по букве карточки на баре выхода по каналу позиции нет, но на следующем баре общее условие (длинный хотя бы один) снова выполнено полосой, и позиция открывается
  заново, то есть правило отличается от объединения `uDN50` только одиночными барами выхода (тест `test_kdn_differs_from_union_only_on_isolated_exit_bars`). Точка в сетку не включена и не считалась."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid23 as G23  # noqa: E402
import cel_grid29 as G29  # noqa: E402
import cel_grid30 as G30  # noqa: E402

FAMILY_RU31 = {"A1A": "вход по обоим, держит канал (eDN)", "A1B": "вход по обоим, держит хотя бы один (hDN)"}
S4W, S3H = G30.S4W, G30.S3H
KIND_RU = {"e": "eDN", "h": "hDN", "k": "kDN"}
# узлы по порядку номеров: (семейство, вид, окно канала N)
NODES = [("A1A", "e", 50), ("A1A", "e", 100), ("A1B", "h", 50), ("A1B", "h", 100)]
RULE_RU = {
    "e": "соединение полосы и канала Дончиана H1 N={n} (вход под тем же фильтром): вход — на баре, где длинные и полоса, и канал; держится, пока длинный канал (состояние полосы после входа не важно); после выхода новый вход — снова по обоим",
    "h": "соединение полосы и канала Дончиана H1 N={n} (вход под тем же фильтром): вход — на баре, где длинные оба; держится, пока длинный хотя бы один; после выхода новый вход — снова по обоим",
    "k": "соединение полосы и канала Дончиана H1 N={n} (вход под тем же фильтром): вход — когда длинный хотя бы один; если за время позиции канал был длинным — выход на первом баре, где канал не длинный, иначе — где не длинная полоса",
}


def make31(fam, kind, n):
    """Точка круга 31 с `dv`: соединение kind (e | h | k) полосы и канала N = n на месте `uDN50` основы S4w."""
    w, tag = G30.all_by_name30()[S4W], f"+{KIND_RU[kind]}{n}"
    assert "+uDN50" in w.name and G23.DN_RU in w.desc and w.rule.endswith("+uDN50"), w.name
    nm, d = w.name[:-3].replace("+uDN50", tag), w.desc.replace(G23.DN_RU, RULE_RU[kind].format(n=n))
    assert nm != w.name[:-3] and d != w.desc
    return replace(w, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=w.cx + 1, bs=S4W, dn=n, ag=KIND_RU[kind], rule=w.rule.replace("+uDN50", tag))


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU31}, {}
    for fam, kind, n in NODES:
        p = make31(fam, kind, n)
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


def krug31():
    """Строки круга 31 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name31():
    """Точки тридцати одного круга по имени; двойники `exd` точек с `dv` круга 31 — в открытии ворот (не в реестре)."""
    out = {**G30.all_by_name30(), **{p.name: p for p in krug31()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug31()
    assert len({p.name for p in g}) == len(g) == 8 and not ({p.name for p in g} & set(G29.all_by_name29()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU31}
    assert cnt == {"A1A": 2, "A1B": 2}, cnt
    print(len(g), "строк круга 31;", cnt, "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.o("top"), p.wm, p.ch, p.cx, p.b, p.dn, p.ag, p.rule)
