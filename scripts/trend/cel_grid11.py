"""Т-007, Л34: сетка круга 11 (CEL_KARTOCHKA.md, «Т-007 … круг 11», объявлена 06.12.2026 21:45 до счёта) — семейства EA, EB, EC, ED, EE, только S4, все точки с `dv`. Сетку не менять после просмотра результатов.
Основы: B4x = H4 p40 m3, B4y = H1 p200 m4. Имя: `<основа>+<правило>[+lm63top{N}w{Nu|iv63|iv126}]+dv`; правила: `mf{L}{h|e}` (EA), `wiv{63|126}` (EB без отбора), `st2{D|H4}{p}x{m}{a|b}` (EC),
`nt{T}g{0|3}` (ED). EB с равными весами и N 5, 7, 8 — точки кругов 4–8 с `dv` общим способом круга 10 (`cel_grid10.div_point`; N = 6 уже в реестре); остальные точки — `P11` (правило считает `cel_sel11`).
Основа без дивидендов (имя без `+dv`, семейство `<EA>0`) — для таблиц «рядом»; в кандидаты не идёт. Соседи для K: EA — шаг по L; EB — шаг по N при тех же весах (без отбора — нет); EC — режимы a и b той же пары и отбора;
ED — шаг по T при том же g; EE — шаг по N при том же L (две точки `st2` — друг друга). Двойник `exd`: имя с `+exd` вместо `+dv` (только для открытия ворот)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid8 as G8  # noqa: E402
import cel_grid9 as G9  # noqa: E402
import cel_grid10 as G10  # noqa: E402

FAMILY_RU11 = {"EA": "фильтр рынка (IMOEX против средней, режимы h и e)", "EB": "число бумаг 5–8 и веса, обратные волатильности", "EC": "две полосы Supertrend на двух таймфреймах",
               "ED": "выход по времени при отсутствии движения", "EE": "сочетания"}
B4X, B4Y = G8.B4X, G8.B4Y
S3_FIXED = "S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv"
PAIRS = [(B4X, "D", 10, 4), (B4X, "D", 20, 3), (B4Y, "H4", 40, 3)]          # (младшая основа, старший ТФ, p, m); для третьей пары старшая — H4 p40 m3


@dataclass(frozen=True)
class P11(G9.P9):
    """Точка круга 11. mf = (L, 'h'|'e'); st2 = (старший ТФ, p, m, 'a'|'b'); nt = (T, g); iv — окно σ весов wiv (0 — равные веса); отбор — `o('top')` (0 — без отбора)."""
    mf: tuple = ()
    st2: tuple = ()
    nt: tuple = ()
    iv: int = 0
    rule: str = ""
    rdesc: str = ""

    @property
    def wts(self):
        return f"1/σ{self.iv}" if self.iv else G2.P2.wts.fget(self)


def twin_name(name):
    return name[:-2] + "exd" if name.endswith("+dv") else name


def sel_tag(n, iv):
    if n:
        return f"+lm63top{n}w" + (f"iv{iv}" if iv else "Nu")
    return f"+wiv{iv}" if iv else ""


def make(spec, fam, rule, n=0, iv=0, mf=(), st2=(), nt=(), desc="", dv="dv"):
    """P11 с правилом rule (часть имени); dv = '' — основа без дивидендов (семейство `<fam>0`)."""
    strat, tf, a, b, f = spec
    stem = G4.stem(*spec)
    nm = stem + rule + sel_tag(n, iv)
    text = "; ".join([f"p={a}; m={b}", desc] + ([f"отбор: топ-{n}, моментум 63 сес."] if n else []) + ([f"веса ∝ 1/σ за {iv} сес."] if iv else ["веса 1/N"] if n else [])
                     + (["дивиденд после налога зачислен (dv)"] if dv else []))
    cx = 1 + int(n > 0) + int(iv > 0) + int(bool(mf)) + 2 * int(bool(st2)) + int(bool(nt))
    return P11(name=nm + ("+dv" if dv else ""), strat="S4", fam=fam if dv else fam + "0", base=nm if dv else stem, tf=tf, a=a, b=b, filt="f0", opts=G2.opts(top=n, wts="N") if (n and not iv) else (G2.opts(top=n) if n else ()),
               lm=63, sel="M", per="M", src=nm if dv else "", dv=dv, r9="dv" if dv else "", desc=text, cx=cx, mf=mf, st2=st2, nt=nt, iv=iv, rule=rule, rdesc=desc)


def build():
    """(новые точки с `dv` в порядке номеров, основы без дивидендов, соседи {имя: [имена]}, узлы {семейство: [имена]})."""
    have, old = set(G10.all_by_name10()), G8.all_by_name8()
    nb, nodes, pts = {}, {f: [] for f in FAMILY_RU11}, {}

    def add(p):
        nodes[p.fam].append(p.name)
        if p.name not in have:
            pts.setdefault(p.name, p)
        return p.name

    for spec in (B4X, B4Y):                                                          # EA
        for mode in ("h", "e"):
            for n in (0, 3, 5):
                items = [((L,), add(make(spec, "EA", f"+mf{L}{mode}", n, mf=(L, mode), desc=f"фильтр рынка: IMOEX прошлой сессии выше SMA {L}; режим {mode}"))) for L in (100, 200)]
                G2._link(nb, items, [[100, 200]])
    for spec in (B4X, B4Y):                                                          # EB
        for w in (None, 63, 126):
            items = []
            for n in (5, 6, 7, 8):
                if w is None:
                    src = G10.lm_src(spec, 63, n, old, {})
                    items.append(((n,), add(G10.div_point(src, "dv", "EB"))))
                else:
                    items.append(((n,), add(make(spec, "EB", "", n, iv=w))))
            G2._link(nb, items, [[5, 6, 7, 8]])
        for w in (63, 126):
            add(make(spec, "EB", "", 0, iv=w))
    for lo, hi_tf, p, m in PAIRS:                                                    # EC
        for n in (0, 3, 5):
            items = [((x,), add(make(lo, "EC", f"+st2{hi_tf}{p}x{m}{x}", n, st2=(hi_tf, p, m, x), desc=f"вторая полоса {hi_tf} p={p} m={m}; выход {x}"))) for x in ("a", "b")]
            G2._link(nb, items, [["a", "b"]])
    for spec in (B4X, B4Y):                                                          # ED
        for n in (3, 5):
            for g in (0, 3):
                items = [((T,), add(make(spec, "ED", f"+nt{T}g{g}", n, nt=(T, g / 100), desc=f"выход по времени: через {T} сес. закрытие не выше входа × (1 + {g} %)"))) for T in (10, 20, 40)]
                G2._link(nb, items, [[10, 20, 40]])
    for spec in (B4X, B4Y):                                                          # EE
        for L in (100, 200):
            items = [((n,), add(make(spec, "EE", f"+mf{L}h", n, iv=63, mf=(L, "h"), desc=f"фильтр рынка: IMOEX выше SMA {L}; режим h"))) for n in (5, 6, 8)]
            G2._link(nb, items, [[5, 6, 8]])
    items = [((n,), add(make(B4X, "EE", "+st2D10x4a", n, iv=63, st2=("D", 10, 4, "a"), desc="вторая полоса D p=10 m=4; выход a"))) for n in (5, 8)]
    G2._link(nb, items, [[5, 8]])
    new = [p for p in pts.values()]
    bases = {}
    for p in new:
        if isinstance(p, P11):
            q = make((p.strat, p.tf, p.a, p.b, "f0"), p.fam[:2], p.rule, p.o("top"), p.iv, p.mf, p.st2, p.nt, p.rdesc, dv="")
            bases.setdefault(q.name, q)
    return new, list(bases.values()), nb, nodes


_CACHE = {}


def _get():
    if "b" not in _CACHE:
        _CACHE["b"] = build()
    return _CACHE["b"]


def krug11():
    """Строки круга 11 по номерам: точки с `dv`, затем основы без дивидендов."""
    new, bases, _, _ = _get()
    return new + bases


def dv_points():
    return _get()[0]


def neighbours_names(name):
    return list(_get()[2].get(name, []))


def family_nodes(fam):
    return list(_get()[3][fam])


def all_by_name11():
    """Точки одиннадцати кругов по имени; двойники `exd` точек с `dv` — в открытии ворот (не в реестре)."""
    out = {**G10.all_by_name10(), **{p.name: p for p in krug11()}}
    for p in dv_points():
        if isinstance(p, P11):
            out[twin_name(p.name)] = replace(p, name=twin_name(p.name), dv="dvs", r9="exd")
    return out


if __name__ == "__main__":
    g = krug11()
    assert len({p.name for p in g}) == len(g) and not ({p.name for p in g} & set(G10.all_by_name10()))
    cnt = {f: len(family_nodes(f)) for f in FAMILY_RU11}
    assert cnt == {"EA": 24, "EB": 28, "EC": 18, "ED": 24, "EE": 14}, cnt
    print(len(g), "строк круга 11;", cnt, "новых с dv:", len(dv_points()))
