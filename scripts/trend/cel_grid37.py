"""Т-009, Л70: сетка круга 37 (CEL_KARTOCHKA.md, «Круг 37 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4 на основе S4x; все точки с `dv`; 2 + 2 + 2 = 6 сочетаний. Сетку не менять после просмотра.
Основа: S4x = `S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63top3wS50+dv` (круг 31, открытие 120); S4w = S4x с `uDN50` (открытие 112) — основа условия на долю. Основа без дивидендов — имя без `+dv`, семейство `<G7A>0`.
Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила: `cel_sel37` (P37: `eqK` — отключение по собственной кривой основы; `wpa252` / `wpr252` — допуск и ранг по прошлой доле прибыльных дней сигнала;
`xuK` — пропуск сессии после выброса вверх), места, веса — `cel_sel25`. Семейства карточки GA…GC в реестре уже заняты ранними кругами, поэтому имена семейств — `G7A`, `G7B`, `G7C`.
G7A (GA, Г84): `eq20`, `eq60` (имя — `S4-H4-p40-m3-L-f0+eqK+mf100e50+hDN50+ch126a63top3wS50+dv`). Соседи — между собой.
G7B (GB, Г85): `wpa252` (допуск; имя — `…+hDN50+ch126a63wpa252top3wS50+dv`) и `wpr252` (ранг; имя — `…+hDN50+wpr252a63top3wS50+dv`). Соседи — между собой.
G7C (GC, Г86): `xu2`, `xu3` (имя — `S4-H4-p40-m3-L-f0+xuk+mf100e50+hDN50+ch126a63top3wS50+dv`). Соседи — между собой."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid36 as G36  # noqa: E402

FAMILY_RU37 = {"G7A": "отключение по собственной кривой (eqK)", "G7B": "допуск и ранг по доле прибыльных дней сигнала (wpa252, wpr252)", "G7C": "пропуск сессии после выброса вверх (xuK)"}
S4W, S3H, S4X = G36.S4W, G36.S3H, G36.S4X
# узлы по порядку номеров: (семейство, вид, аргумент, основа): eq — K сессий; wp — 1 (`wpa252`) | 2 (`wpr252`); xu — k стандартных отклонений
NODES = [("G7A", "eq", 20, S4X), ("G7A", "eq", 60, S4X), ("G7B", "wp", 1, S4X), ("G7B", "wp", 2, S4X), ("G7C", "xu", 2, S4X), ("G7C", "xu", 3, S4X)]
EQ_RU = ("отключение по собственной кривой `eq{k}`: теневой ряд — дневная доходность портфеля самой S4x (с издержками и дивидендами, как в её дневном ряде при исполнении `close`; считается в том же прогоне); в сессию d "
         "веса точки равны весам S4x, если сумма теневых дневных доходностей за {k} сессий по d − 1 включительно больше нуля, иначе все веса на всех барах сессии d равны нулю; пока теневых значений меньше {k} — как у S4x")
WP_RU = ("показатель бумаги на пересмотре в сессию d: среди последних 252 сессий по d − 1 включительно берутся сессии, на первом баре которых состояние сигнала основы по бумаге (`hDN50` без учёта мест и отбора) было "
         "длинным, и считается доля таких сессий с положительной доходностью закрытие к закрытию (закрытие сессии к закрытию предыдущей, с дивидендом, если он есть на рынке точки); меньше 20 таких сессий — показатель "
         "не определён; {how}")
XU_RU = ("пропуск сессии после выброса `xu{k}`: если доходность бумаги закрытие к закрытию за сессию d − 1 больше {k} × стандартное отклонение (ddof = 1) её дневных доходностей за 20 сессий по d − 2 включительно, "
         "в сессию d вес бумаги ноль на всех барах; с сессии d + 1 — снова по состоянию основы (состояние считается непрерывно); место за бумагой сохраняется, веса остальных бумаг не меняются")


@dataclass(frozen=True)
class P37(G36.P36):
    """Точка круга 37: точка круга 36 с `eq` — K сессий отключения по собственной кривой (0 — нет), `wp` (1 — допуск `wpa252`, 2 — ранг `wpr252`; 0 — нет), `xu` — k выброса (0 — нет)."""
    eq: int = 0
    wp: int = 0
    xu: int = 0


def to37(p, **kw):
    """P37 из точки P36 / P35 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G36.P36) if hasattr(p, f.name)}
    d.update(kw)
    return P37(**d)


def make37(fam, kind, arg, src):
    """Точка круга 37 с `dv` на основе src (S4x): eq — `eq{arg}`; wp — `wpa252` (arg = 1) | `wpr252` (arg = 2); xu — `xu{arg}`."""
    x = to37(G36.all_by_name36()[src])
    nm, d, kw = src[:-3], x.desc, {}
    if kind == "eq":
        nm, d, kw = nm.replace("-f0+mf100e50", f"-f0+eq{arg}+mf100e50"), d.replace("; отбор:", "; " + EQ_RU.format(k=arg) + "; отбор:", 1), {"eq": arg}
    elif kind == "wp":
        how = "допуск: к условию `a63` добавляется «показатель определён и не ниже 0,5», место не заменяется" if arg == 1 else "ранг по убыванию показателя вместо `ch126`, бумаги без показателя — после всех, условие `a63` остаётся"
        nm = nm.replace("a63top3", "a63wpa252top3") if arg == 1 else nm.replace("+ch126a63", "+wpr252a63")
        d, kw = d.replace("; отбор:", "; " + WP_RU.format(how=how) + "; отбор:", 1), {"wp": arg, **({} if arg == 1 else {"rk": "wpr252a63"})}
    else:
        nm, d, kw = nm.replace("-f0+mf100e50", f"-f0+xu{arg}+mf100e50"), d.replace("; отбор:", "; " + XU_RU.format(k=arg) + "; отбор:", 1), {"xu": arg}
    assert nm != src[:-3] and d != x.desc, (kind, arg)
    return to37(x, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=x.cx + 1, bs=S4W, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU37}, {}
    for fam, kind, arg, src in NODES:
        p = make37(fam, kind, arg, src)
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


def krug37():
    """Строки круга 37 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name37():
    """Точки тридцати семи кругов по имени; двойники `exd` точек с `dv` круга 37 — в открытии ворот (не в реестре)."""
    out = {**G36.all_by_name36(), **{p.name: p for p in krug37()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug37()
    assert len({p.name for p in g}) == len(g) == 12 and not ({p.name for p in g} & set(G36.all_by_name36()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU37}
    assert cnt == {"G7A": 2, "G7B": 2, "G7C": 2}, cnt
    print(len(g), "строк круга 37;", cnt, "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.tf, p.a, p.b, p.eq, p.wp, p.xu, p.ag, p.dn, p.base)
