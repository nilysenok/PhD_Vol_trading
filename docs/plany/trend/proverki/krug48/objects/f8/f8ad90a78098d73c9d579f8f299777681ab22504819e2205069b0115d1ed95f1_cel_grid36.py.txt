"""Т-009, Л69: сетка круга 36 (CEL_KARTOCHKA.md, «Круг 36 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4; все точки с `dv`; 2 + 2 + 2 = 6 сочетаний. Сетку не менять после просмотра.
Основы: S4x = `S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63top3wS50+dv` (круг 31, открытие 120); S4w = S4x с `uDN50` (открытие 112). Основа без дивидендов — имя без `+dv`, семейство `<F6A>0`.
Двойник `exd` — имя с `+exd` (только в открытии ворот). Правила: `cel_sel36` (P36: `sq126` / `sr126` — ранг с показателем «доходность за 63 сессии / стандартное отклонение дневных доходностей за 126 сессий»;
`lvQ` — допуск спокойных бумаг; `ce` — вход только с первого бара сессии после спокойного дня), места, веса — `cel_sel25`. Семейства карточки FA…FC в реестре уже заняты ранними кругами, поэтому имена
семейств — `F6A`, `F6B`, `F6C`.
F6A (FA, Г81): `sq126` (среднее мест `hh126` и показателя) и `sr126` (ранг только по показателю) вместо `ch126` на S4x (имя — `…+hDN50+sq126a63top3wS50+dv`). Соседи — между собой.
F6B (FB, Г82): `lvQ` на S4x, Q {0,5; 0,67} (имя — `…+hDN50+ch126a63lv50top3wS50+dv`, `lv67`). Соседи — между собой.
F6C (FC, Г83): `ce` на S4x и на S4w (имя — `S4-H4-p40-m3-L-f0+ce+mf100e50+hDN50+…` и `…+ce+mf100e50+uDN50+…`). Соседи — между собой.
Основа для условия на долю прибыльных дней — S4w (поле `bs`); дополнительно карточка требует доли не ниже S4x (проверяется в `cel_doc36`). Поле точки для `ce` — `cz` (поле `ce` круга 29 занято)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_grid35 as G35  # noqa: E402

FAMILY_RU36 = {"F6A": "ранг с доходностью к разбросу (sq126, sr126)", "F6B": "допуск спокойных бумаг (lvQ)", "F6C": "вход после спокойного дня (ce)"}
S4W, S3H, S4X = G35.S4W, G35.S3H, G35.S4X
# узлы по порядку номеров: (семейство, вид, аргумент, основа): sq — 1 (`sq126`) | 2 (`sr126`); lv — Q × 100; cz — 20 (окно среднего истинного диапазона)
NODES = [("F6A", "sq", 1, S4X), ("F6A", "sq", 2, S4X), ("F6B", "lv", 50, S4X), ("F6B", "lv", 67, S4X), ("F6C", "cz", 20, S4X), ("F6C", "cz", 20, S4W)]
SQ_RU = ("ранг — место бумаги = {how}: показатель = доходность за 63 сессии (закрытие к закрытию, c[i] / c[i − 63] − 1) / стандартное отклонение дневных доходностей за 126 сессий (ddof = 1, 126 доходностей), "
         "i — последняя сессия строго раньше пересмотра; нет истории или разброс 0 — бумага в ранг не входит")
LV_RU = ("допуск спокойных бумаг `lv{q}`: на пересмотре бумага допускается, если прошла a63 И стандартное отклонение её дневных доходностей за 126 сессий (по прошлую сессию, ddof = 1) не выше квантили {qf} "
         "(линейная интерполяция, `numpy.quantile`) этого показателя по всем бумагам набора, у которых он определён на ту же дату; место не заменяется (как у a63: освободившееся остаётся пустым)")
CZ_RU = ("вход после спокойного дня `ce`: новая позиция (сигнал основы, а также бумага, получившая место при уже длинном состоянии) открывается только с первого бара сессии d, если истинный диапазон бумаги за "
         "сессию d − 1 (дневной бар из часовых, с учётом закрытия d − 2) не выше простого среднего истинного диапазона за 20 сессий по d − 1 включительно и условие входа основы выполнено на этом баре; иначе "
         "вход откладывается до первой такой сессии; входы внутри сессии не исполняются; выход — как у основы; место на время ожидания остаётся за бумагой (в деньгах)")


@dataclass(frozen=True)
class P36(G35.P35):
    """Точка круга 36: точка круга 35 с `sq` (1 — ранг `sq126`, 2 — `sr126`; 0 — нет), `lv` — Q × 100 допуска `lvQ` (0 — нет), `cz` — окно (20) входа `ce` после спокойного дня (0 — нет)."""
    sq: int = 0
    lv: int = 0
    cz: int = 0


def to36(p, **kw):
    """P36 из точки P35 / P34 / … (поля — как есть) с заменами kw."""
    d = {f.name: getattr(p, f.name) for f in fields(G35.P35) if hasattr(p, f.name)}
    d.update(kw)
    return P36(**d)


def make36(fam, kind, arg, src):
    """Точка круга 36 с `dv` на основе src (S4x | S4w): sq — ранг `sq126` (arg = 1) | `sr126` (arg = 2); lv — допуск `lv{arg}`; cz — вход `ce` (окно arg)."""
    x = to36(G35.all_by_name35()[src])
    nm, d, kw = src[:-3], x.desc, {}
    if kind == "sq":
        tag, how = ("sq126", "среднее перцентильных мест близости к максимуму за 126 сессий и показателя") if arg == 1 else ("sr126", "перцентильное место показателя (ранг только по нему)")
        nm, d, kw = nm.replace("+ch126a63", f"+{tag}a63"), d.replace("; отбор:", "; " + SQ_RU.format(how=how) + "; отбор:", 1), {"sq": arg, "rk": f"{tag}a63"}
    elif kind == "lv":
        nm, d, kw = nm.replace("a63top3", f"a63lv{arg}top3"), d.replace("; отбор:", "; " + LV_RU.format(q=arg, qf=f"{arg / 100:.2f}".replace(".", ",")) + "; отбор:", 1), {"lv": arg}
    else:
        nm, d, kw = nm.replace("-f0+mf100e50", "-f0+ce+mf100e50"), d.replace("; отбор:", "; " + CZ_RU + "; отбор:", 1), {"cz": arg}
    assert nm != src[:-3] and d != x.desc, (kind, arg)
    return to36(x, name=nm + "+dv", fam=fam, base=nm, src=nm, desc=d, cx=x.cx + 1, bs=S4W, **kw)


def build():
    """(новые точки с `dv` в порядке номеров, их основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    nodes, new = {f: [] for f in FAMILY_RU36}, {}
    for fam, kind, arg, src in NODES:
        p = make36(fam, kind, arg, src)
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


def krug36():
    """Строки круга 36 по номерам: новые точки с `dv` (узлы семейств), затем основы без дивидендов узлов."""
    new, bases = _get()[:2]
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name36():
    """Точки тридцати шести кругов по имени; двойники `exd` точек с `dv` круга 36 — в открытии ворот (не в реестре)."""
    out = {**G35.all_by_name35(), **{p.name: p for p in krug36()}}
    for p in dv_points():
        out[G11.twin_name(p.name)] = replace(p, name=G11.twin_name(p.name), dv="dvs", r9="exd")
    return out


def base_of(name):
    """Основа точки для условия на долю — S4w (поле `bs`); у S4w — None."""
    return None if name == S4W else S4W


if __name__ == "__main__":
    g = krug36()
    assert len({p.name for p in g}) == len(g) == 12 and not ({p.name for p in g} & set(G35.all_by_name35()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU36}
    assert cnt == {"F6A": 2, "F6B": 2, "F6C": 2}, cnt
    print(len(g), "строк круга 36;", cnt, "макс. длина имени:", max(len(p.name) for p in g))
    for p in dv_points():
        print(p.name, p.tf, p.a, p.b, p.sq, p.lv, p.cz, p.ag, p.dn, p.base)
