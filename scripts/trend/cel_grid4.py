"""Т-004, Л22: сетка круга 4 (CEL_KARTOCHKA.md, «Круг 4», объявлена 05.12.2026 16:30 до счёта) — семейства M, N, O, P, Q, имена, базы, соседи для K.
Сетку не менять после просмотра результатов. Круги 1–3 не меняются; номера круга 4 — 549 и далее в порядке семейств (внутри — по базам, затем Lm, N).

Перечень карточки даёт 102 точки: M 52 (S3: 2 × 10; S4: 10 + 10 + 12), N 15, O 15, P 10, Q 10. Все точки — только длинные, веса 1/N, отбор в первую сессию месяца (Q — недели) по данным до прошлой сессии.
Базы: S3 H1 N50 M=N, H1 N100 M=N/2; S4 H4 p40 m3 f0, Dh p10 m4 own (дневные бары из часовых), H1 p50 m6 f0.

Имена: M — `<база>+lm{Lm}top{N}wNu`, кроме (126; 4) и (126; 6) у первых четырёх баз — это точки круга 3 `<база>+top{N}wNu` (в круг 4 не входят, соседи в семействе M);
N — `+dm{N}wNu`; O — `+sr{N}wNu`; P — `+top{N}prof252wNu`; Q — `+wk{N}wNu`.
Соседи для K — на один шаг по числовому параметру внутри семейства и базы: M — по Lm {63, 126, 252} и по N {2, 3, 4, 6} (точки круга 3 — узлы сетки); N, O — по N {3, 4, 6}; P, Q — по N {4, 6}.
База для таблиц: M — точка базы без отбора; N, O, P, Q — точка M (126; N) той же базы (то же N, без добавки).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402

FAMILY_RU4 = {"M": "окно моментума и число бумаг", "N": "двойной моментум (абсолютный фильтр против ставки)", "O": "отбор по результату самой стратегии",
              "P": "сильнейшие + прибыльные на окне 252", "Q": "недельный пересмотр отбора"}
BASES = [("S3", "H1", 50, 1, "f0"), ("S3", "H1", 100, 2, "f0"), ("S4", "H4", 40, 3, "f0"), ("S4", "D", 10, 4, "own"), ("S4", "H1", 50, 6, "f0")]
R3_BASES = BASES[:4]                                  # у этих баз точки (126; 4) и (126; 6) посчитаны в круге 3 (`+top{N}wNu`)
LMS, NS_M = (63, 126, 252), (2, 3, 4, 6)
NS = {"N": (3, 4, 6), "O": (3, 4, 6), "P": (4, 6), "Q": (4, 6)}
TAG = {"N": "dm{n}wNu", "O": "sr{n}wNu", "P": "top{n}prof252wNu", "Q": "wk{n}wNu"}
SEL_RU = {"M": "отбор: моментум {lm} сес.", "N": "отбор: моментум 126 сес.; берётся, если доходность за 252 сес. выше накопленной ставки (иначе доля в деньгах)",
          "O": "отбор: ранг по доходности стратегии после комиссии за 252 сес.", "P": "отбор: моментум 126 сес.; торгуются прибыльные на окне 252",
          "Q": "отбор: моментум 126 сес.; пересмотр каждую неделю"}


@dataclass(frozen=True)
class P4(G3.P3):
    """Точка круга 4. sel — семейство M, N, O, P, Q; lm — окно моментума (M, Q: Lm; N, P: 126; у O не используется); per — период пересмотра ('M' месяц, 'W' неделя); N — `o('top')`."""
    sel: str = "M"
    lm: int = 126
    per: str = "M"

    @property
    def params(self):
        return G3.P3.params.fget(self) + "; " + SEL_RU[self.sel].format(lm=self.lm)

    def complexity(self):
        return G3.P3.complexity(self) + int(self.sel != "M")


def stem(strat, tf, a, b, f):
    s = G3.nm_s3(tf, a, b) if strat == "S3" else G3.nm_s4("Dh" if tf == "D" else tf, a, b)
    return f"{s}-L-{f}"


def m_name(spec, lm, n):
    """Имя точки семейства M: у баз R3_BASES при (126; 4 | 6) — точка круга 3."""
    st = stem(*spec)
    return f"{st}+top{n}wNu" if (lm == 126 and n in (4, 6) and spec in R3_BASES) else f"{st}+lm{lm}top{n}wNu"


def _pt(spec, sel, n, name, base, lm=126, per="M"):
    strat, tf, a, b, f = spec
    return P4(name=name, strat=strat, fam=sel, base=base, tf=tf, a=a, b=b, filt=f, dh=tf == "D", opts=G2.opts(top=n, wts="N"), sel=sel, lm=lm, per=per)


def build():
    """(точки круга 4 в порядке номеров, соседи {имя: [имена]}); соседи есть и у точек круга 3 (узлы M), K считается только для точек круга 4."""
    pts, nb = [], {}
    old3 = {p.name for p in G3.krug3()}
    for spec in BASES:                                                         # M
        items = []
        for lm in LMS:
            for n in NS_M:
                nm = m_name(spec, lm, n)
                if nm not in old3:
                    pts.append(_pt(spec, "M", n, nm, stem(*spec), lm))
                items.append(((spec, lm, n), nm))
        G2._link(nb, items, [None, list(LMS), list(NS_M)])
    for sel in ("N", "O", "P", "Q"):
        for spec in BASES:
            items = []
            for n in NS[sel]:
                nm = f"{stem(*spec)}+" + TAG[sel].format(n=n)
                pts.append(_pt(spec, sel, n, nm, m_name(spec, 126, n), per="W" if sel == "Q" else "M"))
                items.append(((spec, n), nm))
            G2._link(nb, items, [None, list(NS[sel])])
    return pts, nb


_CACHE = {}


def krug4():
    if "pts" not in _CACHE:
        _CACHE["pts"], _CACHE["nb"] = build()
    return _CACHE["pts"]


def neighbours_names(name):
    krug4()
    return list(_CACHE["nb"].get(name, []))


def all_by_name4():
    """Точки четырёх кругов по имени."""
    return {**G3.all_by_name3(), **{p.name: p for p in krug4()}}


if __name__ == "__main__":
    g = krug4()
    fam = {}
    for p in g:
        fam[p.fam] = fam.get(p.fam, 0) + 1
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G3.all_by_name3()))
    print(len(g), "точек круга 4;", fam)
