"""Т-005, Л30: сетка круга 9 (CEL_KARTOCHKA.md, «Круг 9», объявлена 06.12.2026 16:50 до счёта) — семейства CA, CB, CC, CD, 104 точки. Сетку не менять после просмотра результатов.
Круги 1–8 не меняются; номера круга 9 — 1051 и далее в порядке семейств.

Основы (как в круге 8): B3x = S3 H1 N50 M=N; B3y = S3 H1 N100 M=N; B4x = S4 H4 p40 m3; B4y = S4 H1 p200 m4. Правила отбора R6: без отбора; `lm63top3`; `lm63top4`; `lm63top6`; `dm63a63top3`; `sq50+lm63top3`.
CA. Дивиденды в доходности (сигнал на сырых ценах): 4 основы × R6 = 24; имя `<точка круга 4–8>+dv`.            CB. Дивиденды в доходности и в сигнале (прямо скорректированный ряд): 24; `+dvs`.
CC. Отсечка как событие (сигнал на скорректированном ряду): `exd` — 4 основы × {без отбора, `lm63top3`} = 8; `runA` — 4 основы без отбора; `runB` — 4 основы без отбора; имена `<основа>+exd|+runA|+runB`.
CD. Внутридневные правила (H1, только длинные, ночью 0): S3i — k {1, 2} × D {0, 1, 5, 20} × условие {c0, cb, cb + отбор `lm63top3`} = 24; S4i — режим {ev, re} × p {20, 50} × m {2, 3} × {без отбора, `lm63top3`} = 16.
Имена CD: `S3i-H1-k{k}-D{D}-L-{c0|cb}` [`+lm63top3wNu`]; `S4i-H1-p{p}-m{m}-L-{ev|re}` [`+lm63top3wNu`]. Веса: без отбора 1/17, с отбором 1/3 (k = 17/3).
Соседи для K: CA, CB — шаг по числу бумаг 3 — 4 — 6 у `lm63` (той же основы и того же семейства); у остальных правил R6 соседей нет, K = мера точки; CC — соседей нет; CD — S3i шаг по D (0 — 1 — 5 — 20)
при тех же k и условии; S4i шаг по p (20 — 50) и по m (2 — 3) при том же режиме и отборе. Итого 24 + 24 + 16 + 40 = 104."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid8 as G8  # noqa: E402

FAMILY_RU9 = {"CA": "дивиденды в доходности", "CB": "дивиденды в доходности и в сигнале (прямо скорректированный ряд)", "CC": "дивидендная отсечка как событие (exd, runA, runB)",
              "CD": "внутридневные правила без ночной позиции (S3i, S4i)"}
R6 = ["", "+lm63top3wNu", "+lm63top4wNu", "+lm63top6wNu", "+dm63a63top3wNu", "+sq50+lm63top3wNu"]
TOPS = {"+lm63top3wNu": 3, "+lm63top4wNu": 4, "+lm63top6wNu": 6}
STEMS = [G8.stem(s) for s in G8.BASES8]
S3I_K, S3I_D, S3I_C = (1, 2), (0, 1, 5, 20), ("c0", "cb", "cbs")
S4I_P, S4I_M, S4I_MODE = (20, 50), (2, 3), ("ev", "re")
OWN = ("src", "dv", "r9", "cnd", "mode", "desc", "cx")
RU = {"dv": "дивиденд после налога 13 % зачислен держателю на закрытии последнего дня с дивидендом", "dvs": "дивиденд зачислен; сигнал на прямо скорректированном ряду",
      "exd": "позиция закрывается на закрытии последнего дня с дивидендом, вход не раньше закрытия дня отсечки; сигнал на скорректированном ряду",
      "runA": "торгуется от первой сессии после объявления до закрытия последнего дня с дивидендом", "runB": "торгуется от первой сессии после объявления до 20 сессий после отсечки; дивиденд зачислен"}


@dataclass(frozen=True)
class P9(G8.P8):
    """Точка круга 9. src — точка кругов 4–8, по которой считается состояние (CA, CB, CC); dv — dv | dvs | '' (CD); r9 — exd | runA | runB | S3i | S4i; cnd — условие дня S3i (c0 | cb | cbs);
    mode — режим S4i (ev | re); desc — описание правила (`params`); cx — сложность."""
    src: str = ""
    dv: str = ""
    r9: str = ""
    cnd: str = ""
    mode: str = ""
    desc: str = ""
    cx: int = 0

    @property
    def params(self):
        return self.desc

    def complexity(self):
        return self.cx


def _copy(pt0, **kw):
    """P9 с полями точки pt0 (общие поля P8) и заменами kw."""
    own = {f.name for f in fields(P9)}
    d = {f.name: getattr(pt0, f.name) for f in fields(pt0) if f.name in own and f.name not in OWN}
    d.update(kw)
    return P9(**d)


def _div_point(src, tag, fam, r9=""):
    name = f"{src.name}+{tag}"
    desc = f"{src.params}; {RU[tag if not r9 else r9]}"
    return _copy(src, name=name, fam=fam, base=src.name, src=src.name, dv=tag if not r9 else "dvs", r9=r9, desc=desc, cx=src.complexity() + 1)


def _cd(name, strat, a, b, top, **kw):
    return P9(name=name, strat=strat, fam="CD", base=kw.pop("base"), tf="H1", a=a, b=b, filt="f0", opts=G2.opts(top=3, wts="N") if top else (), lm=63, sel="M", per="M", **kw)


def build():
    """(точки круга 9 по номерам, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    old, nb, pts = G8.all_by_name8(), {}, []
    for fam, tag in (("CA", "dv"), ("CB", "dvs")):
        for stem in STEMS:
            items = []
            for suf in R6:
                p = _div_point(old[stem + suf], tag, fam)
                pts.append(p)
                if suf in TOPS:
                    items.append(((TOPS[suf],), p.name))
            G2._link(nb, items, [[3, 4, 6]])
    for stem in STEMS:
        for suf in ("", "+lm63top3wNu"):
            pts.append(_div_point(old[stem + suf], "exd", "CC", r9="exd"))
    for r9 in ("runA", "runB"):
        for stem in STEMS:
            pts.append(_div_point(old[stem], r9, "CC", r9=r9))
    b3x, b4y = STEMS[0], STEMS[3]
    for cnd in S3I_C:
        for k in S3I_K:
            items = []
            for d in S3I_D:
                nm = f"S3i-H1-k{k}-D{d}-L-{'c0' if cnd == 'c0' else 'cb'}" + ("+lm63top3wNu" if cnd == "cbs" else "")
                desc = f"S3i: вход выше максимума первых {k} баров дня" + (f" и максимума {d} предыдущих дней" if d else "") + {"c0": "", "cb": "; условие: B3x длинная на закрытии прошлого дня",
                       "cbs": "; условие: B3x длинная на закрытии прошлого дня; отбор: топ-3, моментум 63 сес., веса 1/N"}[cnd] + "; один вход в день; выход — закрытие последнего бара дня"
                pts.append(_cd(nm, "S3", k, d, cnd == "cbs", base=b3x + ("+lm63top3wNu" if cnd == "cbs" else ""), r9="S3i", cnd=cnd, desc=desc, cx=2 + (d > 0) + (cnd != "c0") + (cnd == "cbs")))
                items.append(((d,), nm))
            G2._link(nb, items, [list(S3I_D)])
    for mode in S4I_MODE:
        for top in (0, 1):
            items = []
            for p in S4I_P:
                for m in S4I_M:
                    nm = f"S4i-H1-p{p}-m{m}-L-{mode}" + ("+lm63top3wNu" if top else "")
                    desc = (f"S4i: Supertrend p={p}, m={m} на часовых; " + ("вход на перевороте вверх внутри дня" if mode == "ev" else "вход на втором баре дня при направлении вверх и на перевороте вверх")
                            + "; выход — переворот вниз или последний бар дня" + ("; отбор: топ-3, моментум 63 сес., веса 1/N" if top else ""))
                    pts.append(_cd(nm, "S4", p, m, top, base=b4y + ("+lm63top3wNu" if top else ""), r9="S4i", mode=mode, desc=desc, cx=2 + int(mode == "re") + top))
                    items.append(((p, m), nm))
            G2._link(nb, items, [list(S4I_P), list(S4I_M)])
    nodes = {f: [p.name for p in pts if p.fam == f] for f in FAMILY_RU9}
    return pts, nb, nodes


_CACHE = {}


def krug9():
    if "pts" not in _CACHE:
        _CACHE["pts"], _CACHE["nb"], _CACHE["nodes"] = build()
    return _CACHE["pts"]


def neighbours_names(name):
    """Соседи точки круга 9 (по решётке её семейства); у точки без соседей и у чужой точки — пусто."""
    krug9()
    return list(_CACHE["nb"].get(name, []))


def family_nodes(fam):
    krug9()
    return list(_CACHE["nodes"][fam])


def all_by_name9():
    """Точки девяти кругов по имени."""
    return {**G8.all_by_name8(), **{p.name: p for p in krug9()}}


if __name__ == "__main__":
    g = krug9()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G8.all_by_name8()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU9}
    assert cnt == {"CA": 24, "CB": 24, "CC": 16, "CD": 40} and len(g) == 104, cnt
    print(len(g), "точек круга 9;", cnt)
