"""Т-005, Л28: сетка круга 8 (CEL_KARTOCHKA.md, «Круг 8», объявлена 06.12.2026 15:30 до счёта) — семейства BA, BB, BC, BD, BE, BF. Сетку не менять после просмотра результатов.
Круги 1–7 не меняются; номера круга 8 — 894 и далее в порядке семейств (внутри — по основам, затем по осям, как в списках ниже). Новая точка — та, имени которой нет среди 893 точек кругов 1–7
(уже посчитанные узлы решёток в круг не входят, но стоят в решётках соседями и в таблицах семейств с пометкой).

Основы: S3 — B3x = H1 N50 M=N, B3y = H1 N100 M=N; S4 — B4x = H4 p40 m3, B4y = H1 p200 m4, B4z = H1 p100 m6 (B4z — только подтверждающая основа BF). Только длинные, без фильтра; «отбор» без уточнения —
N сильнейших за 63 сессии, пересмотр в первую сессию месяца, веса 1/N (суффикс `lm63top{N}wNu`).
BA. Окно Lm {63, 126} × N {3…8} на B3x, B3y, B4x, B4y (48 узлов). Имена — как M круга 4 (`G4.m_name`). Соседи — шаг по N внутри основы и окна.
BB. Двойной моментум: N {3, 4, 5, 6, 8} × La {63, 126} × те же основы (40 узлов); имена `<основа>+dm63a{La}top{N}wNu` (правило V круга 5). Соседи — шаг по N.
BC. Иные базы S4: сочетания (ATR, центр) S·hl2, M·hl2, W·med, S·med, M·med × B4x, B4y × {без отбора; N {2, 3, 4}} (40 узлов); имена `<основа>+atr{W|S|M}{hl2|med}` [`+lm63top{N}wNu`].
    S·hl2 по определению — основа (ATR — простое среднее): её точки уже в реестре (кругов 4 и 6) и в круг не входят. Соседи — шаг по N (без отбора соседей нет — справочно).
BD. Пробой после сжатия: q {0,25; 0,5} × основы B3x, B3y, B4x, B4y × {без отбора; N = 3} (16 узлов); имена `<основа>+sq{25|50}` [`+lm63top3wNu`]. Соседи — шаг по q: 25 — 50 — «выключено» (основа).
BE. Вход только на событии под отбором: N {2, 3, 4} × основы B3x, B3y, B4x, B4y (12 узлов); имена `<основа>+ev63top{N}wNu`. Соседи — шаг по N.
BF. S3c (B3x, B3y; подтверждает B4y или B4z) и S4c (B4y, B4z; середина канала N 50 или 100) × выход x1 / x2 × {без отбора; N = 3}: 16 + 16 узлов; имена S3c `<основа>+cf{y|z}x{1|2}`, S4c
    `<основа>+cf{50|100}x{1|2}` [`+lm63top3wNu`]. Числового параметра нет: K_t — среднее по точке и её паре с той же своей основой, тем же выходом и тем же отбором (другая подтверждающая основа).
Итого 48 + 40 + 40 + 16 + 12 + 32 = 188 узлов (итог карточки совпадает с перечнем); новых точек — по реестру.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_grid7 as G7  # noqa: E402

FAMILY_RU8 = {"BA": "число бумаг 3–8, окно моментума 63 и 126", "BB": "двойной моментум при большем числе бумаг", "BC": "иные базы S4: расчёт ATR и центр полосы",
              "BD": "вход на событии «пробой после сжатия диапазона»", "BE": "вход только на событии под отбором", "BF": "S3 и S4 как подтверждение друг друга"}
B3X, B3Y = ("S3", "H1", 50, 1, "f0"), ("S3", "H1", 100, 1, "f0")
B4X, B4Y, B4Z = ("S4", "H4", 40, 3, "f0"), ("S4", "H1", 200, 4, "f0"), ("S4", "H1", 100, 6, "f0")
BASES8 = [B3X, B3Y, B4X, B4Y]
NS_A, NS_B, NS_C, NS_E, LMS_A, LAS_B = (3, 4, 5, 6, 7, 8), (3, 4, 5, 6, 8), (2, 3, 4), (2, 3, 4), (63, 126), (63, 126)
BC_COMBOS = [("S", "hl2"), ("M", "hl2"), ("W", "med"), ("S", "med"), ("M", "med")]
QS = (25, 50)
BF_S4 = {"y": B4Y, "z": B4Z}
ATR_RU, CTR_RU = {"W": "Уайлдер", "S": "простое среднее", "M": "медиана"}, {"hl2": "(high + low)/2", "med": "медиана (high + low)/2"}


@dataclass(frozen=True)
class P8(G4.P4):
    """Точка круга 8 с новым правилом состояния (BC, BD, BE, BF; BA — точки `G4.P4`, BB — `G5.P5`). atr, ctr — расчёт ATR и центр (BC); q — квантиль сжатия (BD); cf — параметры подтверждающей
    основы (BF: S3c — (p, m) Supertrend, S4c — (N,) канала); xit — выход x1 | x2 (BF). Число бумаг — `o('top')` (0 — без отбора)."""
    atr: str = ""
    ctr: str = ""
    q: float = 0.0
    cf: tuple = ()
    xit: int = 0

    @property
    def params(self):
        x = [G3.P3.params.fget(self)]
        x += ["отбор: моментум 63 сес."] if self.o("top") else []
        if self.fam == "BC":
            x.append(f"ATR: {ATR_RU[self.atr]}; центр: {CTR_RU[self.ctr]}")
        elif self.fam == "BD":
            x.append(f"сжатие: ширина/ATR не выше квантили {self.q:g} за 252 прошлые сессии")
        elif self.fam == "BE":
            x.append("вход только по событию после включения в отбор")
        elif self.strat == "S3":
            x.append(f"подтверждение: Supertrend {self.cf[0]}×{self.cf[1]} вверх; выход x{self.xit}")
        else:
            x.append(f"вход выше середины канала {self.cf[0]}; выход x{self.xit}")
        return "; ".join(x)

    def complexity(self):
        return G4.P4.complexity(self) + 1 + (2 if self.fam == "BF" else 0) + int(self.fam == "BC" and (self.atr, self.ctr) != ("S", "hl2"))


def stem(spec):
    return G4.stem(*spec)


def sel_name(spec, n):
    """Имя основы с отбором N (n = 0 — основа без отбора)."""
    return G4.m_name(spec, 63, n) if n else stem(spec)


def _p8(spec, fam, name, base, n, **kw):
    strat, tf, a, b, f = spec
    return P8(name=name, strat=strat, fam=fam, base=base, tf=tf, a=a, b=b, filt=f, opts=G2.opts(top=n, wts="N") if n else (), lm=63, **kw)


def build():
    """(новые точки круга 8 в порядке номеров, соседи {семейство: {имя: [имена]}}, узлы {семейство: [имена]}); соседи и узлы есть и у уже посчитанных точек (узлы решёток); соседи — только внутри семейства."""
    pts, nbf, nodes = [], {k: {} for k in FAMILY_RU8}, {k: [] for k in FAMILY_RU8}
    old = set(G7.all_by_name7())

    def node(fam, p, items=None, co=()):
        nodes[fam].append(p.name)
        if p.name not in old:
            pts.append(p)
        if items is not None:
            items.append((co, p.name))

    for spec in BASES8:                                                          # BA
        for lm in LMS_A:
            items = []
            for n in NS_A:
                nm = G4.m_name(spec, lm, n)
                node("BA", replace(G4._pt(spec, "M", n, nm, stem(spec), lm), fam="BA"), items, (n,))
            G2._link(nbf["BA"], items, [list(NS_A)])
    for spec in BASES8:                                                          # BB
        for la in LAS_B:
            items = []
            for n in NS_B:
                node("BB", replace(G5._p5(spec, "V", f"{stem(spec)}+dm63a{la}top{n}wNu", sel_name(spec, n), n, la=la), fam="BB"), items, (n,))
            G2._link(nbf["BB"], items, [list(NS_B)])
    for spec in (B4X, B4Y):                                                      # BC
        for atr, ctr in BC_COMBOS:
            tag = f"+atr{atr}{ctr}"
            for n in (0,) + NS_C:
                name = (stem(spec) + tag) + (f"+lm63top{n}wNu" if n else "")
                if (atr, ctr) == ("S", "hl2"):
                    name = sel_name(spec, n)
                nodes["BC"].append(name)
                if name not in old:
                    pts.append(_p8(spec, "BC", name, sel_name(spec, n), n, atr=atr, ctr=ctr))
            G2._link(nbf["BC"], [((n,), (sel_name(spec, n) if (atr, ctr) == ("S", "hl2") else f"{stem(spec)}{tag}+lm63top{n}wNu")) for n in NS_C], [list(NS_C)])
    for spec in BASES8:                                                          # BD
        for n in (0, 3):
            items = []
            for q in QS:
                nm = f"{stem(spec)}+sq{q}" + (f"+lm63top{n}wNu" if n else "")
                node("BD", _p8(spec, "BD", nm, sel_name(spec, n), n, q=q / 100), items, (q,))
            G2._link(nbf["BD"], items + [(("off",), sel_name(spec, n))], [list(QS) + ["off"]])
            nbf["BD"].pop(sel_name(spec, n), None)                               # «выключено» — сосед точек BD, но не наоборот (основа — точка своей решётки)
    for spec in BASES8:                                                          # BE
        items = []
        for n in NS_E:
            node("BE", _p8(spec, "BE", f"{stem(spec)}+ev63top{n}wNu", sel_name(spec, n), n), items, (n,))
        G2._link(nbf["BE"], items, [list(NS_E)])
    for own in (B3X, B3Y):                                                       # BF: S3c
        for x in (1, 2):
            for n in (0, 3):
                items = []
                for tag, st in BF_S4.items():
                    nm = f"{stem(own)}+cf{tag}x{x}" + (f"+lm63top{n}wNu" if n else "")
                    node("BF", _p8(own, "BF", nm, sel_name(own, n), n, cf=(st[2], st[3]), xit=x), items, (tag,))
                G2._link(nbf["BF"], items, [["y", "z"]])
    for own in (B4Y, B4Z):                                                       # BF: S4c
        for x in (1, 2):
            for n in (0, 3):
                items = []
                for nn in (50, 100):
                    nm = f"{stem(own)}+cf{nn}x{x}" + (f"+lm63top{n}wNu" if n else "")
                    node("BF", _p8(own, "BF", nm, sel_name(own, n), n, cf=(nn,), xit=x), items, (nn,))
                G2._link(nbf["BF"], items, [[50, 100]])
    return pts, nbf, nodes


_CACHE = {}


def krug8():
    if "pts" not in _CACHE:
        _CACHE["pts"], _CACHE["nb"], _CACHE["nodes"] = build()
        _CACHE["fam"] = {p.name: p.fam for p in _CACHE["pts"]}
    return _CACHE["pts"]


def neighbours_names(name):
    """Соседи новой точки круга 8 (по решётке её семейства); у не новой точки — пусто."""
    krug8()
    fam = _CACHE["fam"].get(name)
    return list(_CACHE["nb"][fam].get(name, [])) if fam else []


def fam_neighbours(fam, name):
    """Соседи узла по решётке семейства (узел — новый или уже посчитанный)."""
    krug8()
    return list(_CACHE["nb"][fam].get(name, []))


def family_nodes(fam):
    """Имена всех узлов решёток семейства (новых и уже посчитанных)."""
    krug8()
    return list(_CACHE["nodes"][fam])


def all_by_name8():
    """Точки восьми кругов по имени."""
    return {**G7.all_by_name7(), **{p.name: p for p in krug8()}}


if __name__ == "__main__":
    g = krug8()
    fam = {}
    for p in g:
        fam[p.fam] = fam.get(p.fam, 0) + 1
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G7.all_by_name7()))
    nodes = {f: len(family_nodes(f)) for f in FAMILY_RU8}
    assert nodes == {"BA": 48, "BB": 40, "BC": 40, "BD": 16, "BE": 12, "BF": 32}, nodes
    print(len(g), "точек круга 8 (новых);", fam, "; узлов:", nodes)
