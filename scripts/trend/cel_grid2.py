"""Т-004, Л20: сетка круга 2 (CEL_KARTOCHKA.md, «Круг 2», объявлена 05.12.2026 15:45 до счёта) — точки семейств A–H, имена, базы, соседи для K.
Сетку не менять после просмотра результатов. Круг 1 (`cel_grid`) не меняется: имена и номера 1–300 те же; номера круга 2 — 301 и далее в порядке семейств.

Соседи для K: на один шаг по числовому параметру внутри объявленной сетки семейства; для семейств B, C, D, E базовая точка (точка круга 1) — сосед крайнего значения
(у выходов и отбора — самого мягкого, у подтверждения и длины SMA — ближнего к базе). Семейства G и H числового параметра не имеют — соседей нет, K = мера точки.
Все точки — только длинные; одни параметры на 17 бумаг (кроме G).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid as G  # noqa: E402

B3 = {"B3a": "S3-H1-N100-MN-L-f0", "B3b": "S3-H1-N100-MN2-L-f0", "B3c": "S3-H1-N200-MN-L-f0", "B3d": "S3-H1-N200-MN2-L-f0"}
B4 = {"B4a": "S4-D-p10-m4-L-own", "B4b": "S4-D-p10-m3-L-own", "B4c": "S4-H4-p40-m3-L-f0"}
FAMILY_RU = {"A": "край сетки и 10-минутные бары", "B": "выходы", "C": "подтверждение входа", "D": "длина SMA фильтра", "E": "отбор бумаг",
             "F": "вход на младшем ТФ по сигналу старшего", "G": "свои параметры у бумаги (составная точка)", "H": "литература без подбора"}


@dataclass(frozen=True)
class P2:
    """Точка круга 2. S3: a = N, b = 1 | 2 (M = N или N/2; mx > 0 — явное M); S4: a = p, b = m. kind: eng — движок `cel_strat2`; mtf — F; g — составная G.
    opts — пары (ключ, значение): stop, time, part, chan, conf, vol, top, prof, wts ('17' | 'N')."""
    name: str
    strat: str
    fam: str
    base: str
    tf: str
    a: int
    b: int
    filt: str = "f0"
    sma: int = 200
    mx: int = 0
    kind: str = "eng"
    opts: tuple = ()
    shorts: bool = False

    def o(self, key, default=0):
        return dict(self.opts).get(key, default)

    @property
    def m_exit(self):
        return self.mx or (self.a if self.b == 1 else self.a // 2)

    @property
    def wts(self):
        return "1/N" if self.o("wts", "17") == "N" else "1/17"

    @property
    def params(self):
        x = [f"N={self.a}; M={self.m_exit}" if self.strat == "S3" else f"p={self.a}; m={self.b}"]
        names = {"stop": "стоп {}×ATR", "time": "время {}", "part": "частичный {}×ATR", "chan": "канал {} дн.", "conf": "подтв. {} закр.", "top": "топ-{}", "prof": "прибыльные {} сес."}
        x += [names[k].format(v) for k, v in self.opts if k in names]
        x += ["объём ×1,5"] if self.o("vol") else []
        x += [f"SMA {self.sma}"] if self.sma != 200 else []
        x += ["веса 1/N"] if self.wts == "1/N" else []
        return "; ".join(x)

    def complexity(self):
        return int(self.filt != "f0") + len([k for k, _ in self.opts if k != "wts"]) + int(self.sma != 200) + int(self.kind != "eng")


def opts(**kw):
    return tuple(kw.items())


def _from_base(bn, fam, tag="", **kw):
    c = G.by_name()[bn]
    d = dict(strat=c.strat, fam=fam, base=bn, tf=c.tf, a=c.a, b=c.b, filt=c.filt)
    d.update({k: v for k, v in kw.items() if k not in ("name",)})
    return P2(name=kw.get("name", bn + tag), **d)


def _plain(strat, tf, a, b, filt, fam, mx=0, base=""):
    return P2(name=G.Point(strat, tf, a, b, False, filt).name if not mx else f"{strat}-{tf}-N{a}-M{mx}-L-{filt}", strat=strat, fam=fam, base=base, tf=tf, a=a, b=b, filt=filt, mx=mx)


def _link(nb, items, orders):
    """items: [(координаты, имя)]; orders: упорядоченные значения по каждой оси (None — ось только группирует). Соседи — рядом по порядку на числовой оси."""
    for ax, order in enumerate(orders):
        if order is None:
            continue
        groups = {}
        for co, name in items:
            groups.setdefault(co[:ax] + co[ax + 1:], []).append((order.index(co[ax]), name))
        for g in groups.values():
            g.sort()
            for (_, x), (_, y) in zip(g, g[1:]):
                if x != y:
                    nb.setdefault(x, [])
                    nb.setdefault(y, [])
                    for p, q in ((x, y), (y, x)):
                        if q not in nb[p]:
                            nb[p].append(q)


def build():
    """Возвращает (точки в порядке номеров, соседи {имя: [имена]}) — соседи есть и у точек круга 1 (базы), но K считается только для точек круга 2."""
    pts, nb = [], {}

    def add(p):
        pts.append(p)
        return p.name

    # A. Край сетки и M10
    items = []
    for n in (25, 50):
        for b in (1, 2):
            for f in ("f0", "own"):
                items.append(((b, f, n), add(_plain("S3", "H1", n, b, f, "A"))))
    _link(nb, items, [None, None, [25, 50]])
    items = []
    for n in (150, 300, 600, 1200):
        for b in (1, 2):
            items.append(((b, n), add(_plain("S3", "M10", n, b, "f0", "A"))))
    _link(nb, items, [None, [150, 300, 600, 1200]])
    items = []
    for p in (5, 7):
        for m in (2, 3, 4, 5):
            for f in ("f0", "own"):
                items.append(((f, p, m), add(_plain("S4", "D", p, m, f, "A"))))
    _link(nb, items, [None, [5, 7], [2, 3, 4, 5]])
    items = []
    for p in (100, 200):
        for m in (6, 10, 14):
            items.append(((p, m), add(_plain("S4", "M10", p, m, "f0", "A"))))
    _link(nb, items, [[100, 200], [6, 10, 14]])
    # B. Выходы
    for bn in (B3["B3a"], B3["B3c"]):
        for key, vals in (("stop", (3, 5, 8)), ("time", (90, 180, 360)), ("part", (4, 8))):
            items = [((key, v), add(_from_base(bn, "B", f"+{key}{v}", opts=opts(**{key: v})))) for v in vals] + [((key, "base"), bn)]
            _link(nb, items, [None, list(vals) + ["base"]])
    for bn in B4.values():
        for key, vals in (("time", (20, 40)), ("part", (4, 8)), ("chan", (10, 20))):
            items = [((key, v), add(_from_base(bn, "B", f"+{key}{v}", opts=opts(**{key: v})))) for v in vals] + [((key, "base"), bn)]
            _link(nb, items, [None, list(vals) + ["base"]])
    # C. Подтверждение входа
    for bn in (B3["B3a"], B3["B3c"]):
        items = [(("c", v), add(_from_base(bn, "C", f"+conf{v}", opts=opts(conf=v)))) for v in (2, 3)] + [(("c", 1), bn)]
        _link(nb, items, [None, [1, 2, 3]])
        v1 = add(_from_base(bn, "C", "+obem", opts=opts(vol=1.5)))
        _link(nb, [(("v", 1), v1), (("v", 0), bn)], [None, [0, 1]])
    for bn in B4.values():
        items = [(("c", v), add(_from_base(bn, "C", f"+conf{v}", opts=opts(conf=v)))) for v in (2, 3)] + [(("c", 1), bn)]
        _link(nb, items, [None, [1, 2, 3]])
    # D. Длина SMA фильтра (SMA 200 — круг 1; базовая точка — сосед ближнего к ней значения 100)
    for bn in (B3["B3a"], B3["B3b"], B4["B4a"]):
        for f in ("own", "mkt"):
            items = []
            for n in (50, 100):
                c = G.by_name()[bn]
                nm = f"{bn[:bn.rindex('-')]}-{f}-sma{n}"
                items.append((n, add(P2(name=nm, strat=c.strat, fam="D", base=bn, tf=c.tf, a=c.a, b=c.b, filt=f, sma=n))))
            _link(nb, [((f, n), nm) for (n, nm) in items] + [((f, "base"), bn)], [None, [50, 100, "base"]])
    # E. Отбор бумаг
    for bn in (B3["B3a"], B3["B3b"], B4["B4a"], B4["B4c"]):
        for w in ("17", "N"):
            items = [((w, n), add(_from_base(bn, "E", f"+top{n}w{w}", opts=opts(top=n, wts=w)))) for n in (4, 6, 9)] + [((w, 17), bn)]
            _link(nb, items, [None, [4, 6, 9, 17]])
        items = [(("p", n), add(_from_base(bn, "E", f"+prof{n}", opts=opts(prof=n)))) for n in (252, 504)] + [(("p", "base"), bn)]
        _link(nb, items, [None, [252, 504, "base"]])
    # F. Вход на младшем ТФ (H1) по сигналу старшего (D, завершённые дни)
    items = []
    for n in (20, 40, 55):
        for b in (1, 2):
            items.append(((b, n), add(P2(name=f"S3-F-N{n}-M{'N' if b == 1 else 'N2'}-L-f0", strat="S3", fam="F", base="", tf="H1", a=n, b=b, kind="mtf"))))
    _link(nb, items, [None, [20, 40, 55]])
    items = []
    for m in (3, 4):
        for f in ("f0", "own"):
            items.append(((f, m), add(P2(name=f"S4-F-p10-m{m}-L-{f}", strat="S4", fam="F", base="", tf="H1", a=10, b=m, filt=f, kind="mtf"))))
    _link(nb, items, [None, [3, 4]])
    # G. Составная точка (параметры по бумагам — `cel_sel.select_g`), H. Литература
    for s in ("S3", "S4"):
        add(P2(name=f"{s}-G-L", strat=s, fam="G", base="", tf="mix", a=0, b=0, kind="g"))
    add(P2(name="S3-D-N55-M20-L-f0", strat="S3", fam="H", base="", tf="D", a=55, b=1, mx=20))
    return pts, nb


_CACHE = {}


def krug2():
    if "pts" not in _CACHE:
        _CACHE["pts"], _CACHE["nb"] = build()
    return _CACHE["pts"]


def neighbours_names(name):
    krug2()
    return list(_CACHE["nb"].get(name, []))


def all_by_name():
    """Точки обоих кругов по имени (круг 1 — `cel_grid.Point`, круг 2 — `P2`)."""
    return {**G.by_name(), **{p.name: p for p in krug2()}}


if __name__ == "__main__":
    g = krug2()
    fam = {}
    for p in g:
        fam[p.fam] = fam.get(p.fam, 0) + 1
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G.by_name()))
    print(len(g), "точек круга 2;", fam)
