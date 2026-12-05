"""Т-004, Л21: сетка круга 3 (CEL_KARTOCHKA.md, «Круг 3», объявлена 05.12.2026 16:20 до счёта) — точки семейств I, J, K, L, имена, базы, соседи для K.
Сетку не менять после просмотра результатов. Круги 1–2 (`cel_grid`, `cel_grid2`) не меняются; номера круга 3 — 442 и далее в порядке семейств.

Перечень карточки даёт 107 точек: I 24; J 24 + J+I 16; K 21 (S3: 8 + 3 + 2; S4: 2 + 1 + 2 + 3); L 22 (6 + 4 + 12). Дневные точки (`Dh`) стоят на барах из часовых (`cel_dannye3`).
Точки K и L — элементы круга 2 (P2: движок `cel_strat2`, отбор `cel_sel`); I, J, J+I — правила `cel_strat3` (поле `rule`).

Соседи для K — на один шаг по числовому параметру семейства внутри объявленной сетки: I — по N базы (у S4 — по m дневных баз; у баз H4 и H1 соседей нет); J, J+I — по L и по N базы
(у S4 — по m дневных баз); K — по T, по W (окно «прибыльных»), по N, по p и m; L — по N, по m, по N отбора. Базовая точка «выключено» соседом не считается (в карточке не названа).
Исключение: `S4-H4-p40-m3-L-f0+prof252` (круг 2) — существующая точка сетки H4 p {20, 40} × m {3, 4}, соседняя; в круг 3 не входит (карточка: «считается 3 новых»).
`S3-H1-N100-MN-L-f0+prof252h` совпадает по определению с точкой круга 2 `…+prof252`; перечень требует 3 точки, поэтому пересчитана на барах из часовых (имя с `h`) как новая.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402

FAMILY_RU3 = {"I": "короткие только в медвежьем рынке", "J": "абсолютный моментум против ставки (J и J+I)", "K": "сочетания элементов круга 2", "L": "пересчёт на исправленных определениях"}
S3_BASES = [(n, b) for n in (25, 50, 100, 200) for b in (1, 2)]
S4_BASES = [("D", 10, 3), ("D", 10, 4), ("H4", 40, 3), ("H1", 50, 6)]
EXISTING_PROF = "S4-H4-p40-m3-L-f0+prof252"          # круг 2, не пересчитывается
RULE_RU = {"I": "короткие при медвежьем рынке", "J": "моментум против ставки", "JI": "моментум + короткие при медвежьем рынке"}


@dataclass(frozen=True)
class P3(G2.P2):
    """Точка круга 3. rule: '' (элементы круга 2), 'I' (ib 'b' / 'bb'), 'J' (lb — окно L), 'JI'. dh — дневные бары из часовых (tf в реестре — Dh)."""
    rule: str = ""
    ib: str = "b"
    lb: int = 0
    dh: bool = False

    @property
    def tf_label(self):
        return "Dh" if self.dh else self.tf

    @property
    def params(self):
        x = [G2.P2.params.fget(self)]
        if self.rule:
            x.append(RULE_RU[self.rule] + (f"; {'индекс' if self.ib == 'b' else 'индекс и бумага'} ниже SMA {self.sma}" if self.rule != "J" else "") + (f"; L={self.lb}" if self.lb else ""))
        return "; ".join(x + (["бары из часовых"] if self.dh else []))

    def complexity(self):
        return super().complexity() + int(self.shorts) + int(self.rule == "JI") + int(self.dh)


def nm_s3(tf, n, b):
    return f"S3-{tf}-N{n}-M{'N' if b == 1 else 'N2'}"


def nm_s4(tf, p, m):
    return f"S4-{tf}-p{p}-m{m}"


def _base_name(strat, tf, a, b):
    """База для таблиц: точка «только длинные, без фильтра» (круги 1–2; для дневных — Dh из семейства L)."""
    return f"{nm_s3(tf, a, b)}-L-f0" if strat == "S3" else f"{nm_s4('Dh' if tf == 'D' else tf, a, b)}-L-f0"


def _rule_pt(strat, tf, a, b, rule, tag, **kw):
    dh = tf == "D"
    stem = nm_s3(tf, a, b) if strat == "S3" else nm_s4("Dh" if dh else tf, a, b)
    return P3(name=f"{stem}-{tag}", strat=strat, fam="I" if rule == "I" else "J", base=_base_name(strat, tf, a, b), tf=tf, a=a, b=b, filt=tag, rule=rule,
              shorts=rule in ("I", "JI"), dh=dh, **kw)


def _k_base(name):
    """База для таблиц семейства K: точка круга 2 без последнего элемента."""
    return name.rsplit("+", 1)[0] if name.count("+") > 1 else name.split("+")[0]


def build():
    """(точки в порядке номеров, соседи {имя: [имена]}); соседи — и у существующей точки EXISTING_PROF."""
    pts, nb = [], {}
    old = G2.all_by_name()
    assert EXISTING_PROF in old

    def add(p):
        pts.append(p)
        return p.name

    items = [((ib, b, n), add(_rule_pt("S3", "H1", n, b, "I", "I" + ib, ib=ib))) for ib in ("b", "bb") for n, b in S3_BASES]     # I: оси — (Ib/Ibb, M, N)
    G2._link(nb, items, [None, None, [25, 50, 100, 200]])
    items = [((ib, tf, a, m), add(_rule_pt("S4", tf, a, m, "I", "I" + ib, ib=ib))) for ib in ("b", "bb") for tf, a, m in S4_BASES]  # S4: (Ib/Ibb, ТФ, p, m)
    G2._link(nb, items, [None, None, None, [3, 4, 6]])
    for rule, only in (("J", None), ("JI", (50, 100))):                # J, J+I: оси — (L, M | ключ базы, N | m)
        for strat in ("S3", "S4"):
            if strat == "S3":
                items = [((lb, b, n), add(_rule_pt("S3", "H1", n, b, rule, f"{rule}{lb}", lb=lb))) for lb in (126, 252) for n, b in S3_BASES if only is None or n in only]
                G2._link(nb, items, [[126, 252], None, [25, 50, 100, 200]])
            else:
                items = [((lb, tf, a, m), add(_rule_pt("S4", tf, a, m, rule, f"{rule}{lb}", lb=lb))) for lb in (126, 252) for tf, a, m in S4_BASES]
                G2._link(nb, items, [[126, 252], None, None, [3, 4, 6]])

    def k3(name, strat, tf, a, b, kind="eng", **o):
        return P3(name=name, strat=strat, fam="K", base=_k_base(name), tf=tf, a=a, b=b, kind=kind, opts=G2.opts(**o))

    items = [((b, n, t), add(k3(f"{nm_s3('H1', n, b)}-L-f0+time{t}", "S3", "H1", n, b, time=t))) for n in (25, 50) for b in (1, 2) for t in (90, 180)]
    G2._link(nb, items, [None, [25, 50], [90, 180]])
    items = [((n,), add(k3(f"S3-H1-N{n}-MN-L-f0+prof252{'h' if n == 100 else ''}", "S3", "H1", n, 1, prof=252))) for n in (25, 50, 100)]
    G2._link(nb, items, [[25, 50, 100]])
    for b in (1, 2):
        add(k3(f"S3-F-N20-M{'N' if b == 1 else 'N2'}-L-f0+prof252", "S3", "H1", 20, b, kind="mtf", prof=252))
    items = [((t,), add(k3(f"S4-H4-p40-m3-L-f0+prof252+time{t}", "S4", "H4", 40, 3, prof=252, time=t))) for t in (20, 40)]
    G2._link(nb, items, [[20, 40]])
    add(k3("S4-H4-p40-m3-L-f0+prof252+part4", "S4", "H4", 40, 3, prof=252, part=4))
    items = [((w,), add(k3(f"S4-H1-p50-m6-L-f0+prof{w}", "S4", "H1", 50, 6, prof=w))) for w in (252, 504)]
    G2._link(nb, items, [[252, 504]])
    items = [((p, m), add(k3(f"S4-H4-p{p}-m{m}-L-f0+prof252", "S4", "H4", p, m, prof=252))) for p in (20, 40) for m in (3, 4) if (p, m) != (40, 3)] + [((40, 3), EXISTING_PROF)]
    G2._link(nb, items, [[20, 40], [3, 4]])

    for b in (1, 2):                                                    # L: пересчёты
        items = [((b, n), add(P3(name=f"{nm_s3('Dh', n, b)}-L-f0", strat="S3", fam="L", base=f"{nm_s3('D', n, b)}-L-f0", tf="D", a=n, b=b, dh=True))) for n in (20, 40, 55)]
        G2._link(nb, items, [None, [20, 40, 55]])
    for f in ("f0", "own"):
        items = [((f, m), add(P3(name=f"{nm_s4('Dh', 10, m)}-L-{f}", strat="S4", fam="L", base=f"{nm_s4('D', 10, m)}-L-{f}", tf="D", a=10, b=m, filt=f, dh=True))) for m in (3, 4)]
        G2._link(nb, items, [None, [3, 4]])
    for strat, tf, a, b, f in (("S3", "H1", 50, 1, "f0"), ("S3", "H1", 100, 2, "f0"), ("S4", "H4", 40, 3, "f0"), ("S4", "D", 10, 4, "own")):
        dh = tf == "D"
        stem = nm_s3(tf, a, b) if strat == "S3" else nm_s4("Dh" if dh else tf, a, b)
        prev = f"{nm_s3(tf, a, b) if strat == 'S3' else nm_s4(tf, a, b)}-L-{f}"
        items = [((n,), add(P3(name=f"{stem}-L-{f}+top{n}wNu", strat=strat, fam="L", base=f"{prev}+top{n}wN" if f"{prev}+top{n}wN" in old else f"{stem}-L-{f}", tf=tf, a=a, b=b,
                               filt=f, dh=dh, opts=G2.opts(top=n, wts="N")))) for n in (4, 6, 9)]
        G2._link(nb, items, [[4, 6, 9]])
    return pts, nb


_CACHE = {}


def krug3():
    if "pts" not in _CACHE:
        _CACHE["pts"], _CACHE["nb"] = build()
    return _CACHE["pts"]


def neighbours_names(name):
    krug3()
    return list(_CACHE["nb"].get(name, []))


def all_by_name3():
    """Точки трёх кругов по имени."""
    return {**G2.all_by_name(), **{p.name: p for p in krug3()}}


if __name__ == "__main__":
    g = krug3()
    fam = {}
    for p in g:
        fam[p.fam] = fam.get(p.fam, 0) + 1
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G2.all_by_name()))
    print(len(g), "точек круга 3;", fam)
