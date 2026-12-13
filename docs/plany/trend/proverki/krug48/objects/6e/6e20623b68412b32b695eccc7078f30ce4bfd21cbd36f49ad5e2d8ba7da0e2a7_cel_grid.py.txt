"""Т-004, Л19: сетка круга 1 (CEL_KARTOCHKA.md, объявлена до счёта) — точки, имена, соседи, простота. Сетку не менять после просмотра результатов."""
from __future__ import annotations

from dataclasses import dataclass

S3_N = {"D": (20, 40, 55, 80, 120), "H4": (40, 80, 120, 240), "H1": (100, 200, 400, 800)}
S4_P = {"D": (10, 20), "H4": (20, 40), "H1": (50, 100)}
S4_M = {"D": (2, 3, 4, 5), "H4": (3, 4, 5, 6), "H1": (4, 6, 8, 10)}
TFS = ("D", "H4", "H1")
FILTERS = ("f0", "own", "mkt")        # нет; свой долгий тренд (SMA 200 дней бумаги); рынок (SMA 200 дней IMOEX)
FILTER_RU = {"f0": "нет", "own": "свой тренд", "mkt": "рынок"}
SIDES_RU = {True: "длинные и короткие", False: "только длинные"}


@dataclass(frozen=True)
class Point:
    """S3: a = N, b = 1 (M = N) или 2 (M = N/2). S4: a = p (период ATR), b = m (множитель)."""
    strat: str
    tf: str
    a: int
    b: int
    shorts: bool
    filt: str

    @property
    def m_exit(self):
        return self.a if self.b == 1 else self.a // 2

    @property
    def name(self):
        side = "LS" if self.shorts else "L"
        if self.strat == "S3":
            return f"S3-{self.tf}-N{self.a}-M{'N' if self.b == 1 else 'N2'}-{side}-{self.filt}"
        return f"S4-{self.tf}-p{self.a}-m{self.b}-{side}-{self.filt}"

    @property
    def params(self):
        if self.strat == "S3":
            return f"N={self.a}; M={self.m_exit}"
        return f"p={self.a}; m={self.b}"

    def complexity(self):
        """Условий у точки: фильтр (1) + короткие (1). При равенстве K выигрывает простая."""
        return int(self.filt != "f0") + int(self.shorts)


def points(strat):
    out = []
    for tf in TFS:
        base = [(n, b) for n in S3_N[tf] for b in (1, 2)] if strat == "S3" else [(p, m) for p in S4_P[tf] for m in S4_M[tf]]
        for a, b in base:
            for shorts in (True, False):
                for f in FILTERS:
                    out.append(Point(strat, tf, a, b, shorts, f))
    return out


def krug1():
    """300 точек в порядке номеров: S3 (156), затем S4 (144)."""
    return points("S3") + points("S4")


def neighbours(pt):
    """Соседи на один шаг по числовому параметру: S3 — по N (M масштабируется с N); S4 — по p и по m отдельно."""
    def step(vals, v):
        i = vals.index(v)
        return [vals[j] for j in (i - 1, i + 1) if 0 <= j < len(vals)]
    out = []
    if pt.strat == "S3":
        out += [Point(pt.strat, pt.tf, n, pt.b, pt.shorts, pt.filt) for n in step(S3_N[pt.tf], pt.a)]
    else:
        out += [Point(pt.strat, pt.tf, p, pt.b, pt.shorts, pt.filt) for p in step(S4_P[pt.tf], pt.a)]
        out += [Point(pt.strat, pt.tf, pt.a, m, pt.shorts, pt.filt) for m in step(S4_M[pt.tf], pt.b)]
    return out


def by_name():
    return {p.name: p for p in krug1()}


if __name__ == "__main__":
    g = krug1()
    assert len(g) == 300 and len({p.name for p in g}) == 300
    assert len(points("S3")) == 156 and len(points("S4")) == 144
    print(len(g), "точек; соседей у S3-D-N20:", len(neighbours(g[0])))
