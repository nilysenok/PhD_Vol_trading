"""Т-009, Л62: сетка круга 30 (CEL_KARTOCHKA.md, «Круг 30 — сетка разработки», объявлена 09.12.2026 до счёта) — семейства ZA–ZC, только S4; все точки с `dv`; 3 + 2 + 2 = 7 сочетаний. Сетку не менять после просмотра.
Основа S4w = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+ch126a63top3wS50+dv` (круг 26, VA01). Основа без дивидендов — имя без `+dv`, семейство `<ZA>0`. Двойник `exd` — имя с `+exd` (только в открытии ворот).
Правила считает `cel_sel25` (P25) с ветками `cel_sel30` (P30: условие `maW`); состояние бумаг — как у основы (`cel_sel22.states22`; у основ с `aDN` — `cel_sel23.and_states`).
ZA (Г63): хвост S4w `+ch126a63top3wS50+dv` на трёх основах сигнала из реестра разработки: `cel_pick30.choose_bases` (точки S4 с хвостом `+dm63a63top3wNu+dv`, основа — часть имени до хвоста, кроме
  `S4-H4-p40-m3-L-f0+mf100e50+uDN50`, порядок по `wr_t` убыванием, при равенстве больший Шарп, первые три из совместимых с хвостом). Выбор записан константой BASES (тест сверяет её с функцией по реестру). Соседи — между собой.
ZB (Г64): `maW`, W {100; 200} — к допуску `a63` на пересмотре добавлено условие: закрытие прошлой сессии выше средней дневных закрытий за W сессий по прошлую включительно; бумага проходит обе проверки; место не
  заменяется (как у `a63`). Имя — `…+ch126a63maWtop3wS50+dv`. Соседи — между собой.
ZC (Г65): `top1wNu` на основе сигнала S4w: ранг `ch126` и ранг `hh126`; одно место, вес бумаги 1 при сигнале (у неполного входа — множитель основы), сумма весов ≤ 1. Соседи — между собой.
Основа для условия на долю прибыльных дней — S4w у всех точек (поле `bs`; карточка: «не меньше 0,1 п. п. к S4w»)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid27 as G27  # noqa: E402
import cel_grid29 as G29  # noqa: E402

FAMILY_RU30 = {"ZA": "хвост S4w на других основах сигнала", "ZB": "допуск по собственной длинной средней (maW)", "ZC": "одно место с полным весом (top1wNu)"}
S4W, S3H = G29.S4W, G29.S3H
BASES = ["S4-H4-p40-m3-L-f0+mf100e50+aDN50", "S4-H4-p40-m5-L-f0+mf100e50+uDN50", "S4-H4-p40-m3-L-f0+mf100e50+aDN100"]
# узлы по порядку номеров: (семейство, вид, аргумент): za — основа сигнала; ma — окно W; t1 — ранг (ch | hh)
NODES = [("ZA", "za", BASES[0]), ("ZA", "za", BASES[1]), ("ZA", "za", BASES[2]), ("ZB", "ma", 100), ("ZB", "ma", 200), ("ZC", "t1", "ch"), ("ZC", "t1", "hh")]
TAIL_DM, TAIL_ZA = "+dm63a63top3wNu+dv", "+ch126a63top3wS50+dv"
ONE_RU = "; одно место, вес бумаги 1 при сигнале (у неполного входа — множитель основы)"


@dataclass(frozen=True)
class P30(G29.P29):
    """Точка круга 30: точка круга 29 с условием допуска `maW` (ma — окно W средней дневных закрытий; 0 — нет)."""
    ma: int = 0


def to30(p, **kw):
    """P30 из точки P29 / P28 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G29.P29) if hasattr(p, f.name)}
    d.update(kw)
    return P30(**d)


def make30(fam, kind, arg):
    """Точка круга 30 с `dv`: za — основа сигнала arg с хвостом S4w; ma — S4w с условием `maW` (arg = W); t1 — S4w с одним местом и весом 1 (arg: ch | hh — ранг)."""
    allp, w = G29.all_by_name29(), to30(G29.all_by_name29()[S4W])
    nm, d, kw = S4W[:-3], w.desc, {}
    if kind == "za":
        q = allp[arg + TAIL_DM]
        nm = arg + TAIL_ZA[:-3]
        d = q.desc.replace("ранг — доходность за 63 сес.", G27.RANK_RU).replace("; веса 1/N", G25.WS50_RU)
        assert d.count(G27.RANK_RU) == 1 and G25.WS50_RU in d, arg
        return to30(q, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=q.cx + 1, bs=S4W, wm="S50", rk="ch126a63", ch=126, r9=w.r9)       # хвост S4w (ранг `ch126`, веса `wS50`) — на единицу сложнее основы `dm63`
    if kind == "ma":
        nm, d = nm.replace("ch126a63", f"ch126a63ma{arg}"), d.replace(G27.ABS_RU, G27.ABS_RU + f" и закрытие прошлой сессии выше средней дневных закрытий за {arg} сес. по прошлую включительно (`ma{arg}`)")
        kw = {"ma": arg, "rk": f"ch126a63ma{arg}"}
    else:
        top = G2.opts(top=1, wts="N")
        nm, d, kw = nm.replace("top3wS50", "top1wNu"), d.replace("отбор: топ-3", "отбор: топ-1").replace(G25.WS50_RU, ONE_RU), {"opts": top, "wm": "Nu"}
        if arg == "hh":
            nm, d = nm.replace("ch126a63", "hh126a63"), d.replace(G27.RANK_RU, G25.RANK_RU["hh"].format(n=126))
            kw.update(ch=0, hh=126, rk="hh126a63")
    assert nm != S4W[:-3] and d != w.desc, (kind, arg)
    return to30(w, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=w.cx + 1, bs=S4W, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU30}, {}
    for fam, kind, arg in NODES:
        p = make30(fam, kind, arg)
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


def krug30():
    """Строки круга 30 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name30():
    """Точки тридцати кругов по имени; двойники `exd` точек с `dv` круга 30 — в открытии ворот (не в реестре)."""
    out = {**G29.all_by_name29(), **{p.name: p for p in krug30()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug30()
    assert len({p.name for p in g}) == len(g) == 14 and not ({p.name for p in g} & set(G29.all_by_name29()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU30}
    assert cnt == {"ZA": 3, "ZB": 2, "ZC": 2}, cnt
    print(len(g), "строк круга 30;", cnt, "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.o("top"), p.wm, p.ma, p.ch, p.hh, p.cx, p.b, p.dn, p.ag)
