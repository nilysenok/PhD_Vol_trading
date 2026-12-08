"""Т-009, Л58: правила круга 26 (CEL_KARTOCHKA.md, «Круг 26 — сетка разработки», объявлена 08.12.2026 до счёта) — только S4: составные ранги. Всё остальное — как в круге 25 (`cel_sel25`: состояния основы, условие
`a63`, пересмотр в первую сессию месяца, три места, веса `Nu` / `wS50`, сумма весов ≤ 1 — проверка-утверждение в счёте позиций); точка P26 идёт через `cel_sel25.positions25`, счёт ранга берётся здесь
(`cel_sel25.scores25` передаёт точки с `cm` или `cr` сюда).

Место бумаги — как у составного ранга круга 20 (`cel_sel20.pct_places`): (число бумаг со строго меньшим значением + (число равных − 1) / 2) / (n − 1) среди бумаг, у которых есть ВСЕ слагаемые (n — их число);
счёт точки — среднее мест; бумага без любого слагаемого — −inf (в ранг не входит). Только прошлое: все слагаемые — по данным до последней сессии строго раньше первой сессии периода пересмотра.
chA.B. Слагаемые: `hhA` (`cel_sel24.hh_scores`) и доходность за B сессий (`cel_sel4.mom_scores`; B = 63, если cr = 0): `ch126` = `ch126.63`.
c3. Слагаемые: `hh126`, доходность за 63 сессии, остаточный моментум `rb126` (`cel_sel19.resid_scores`, окно 126 — определение круга 19).
cq126. Слагаемые: `hh126` и остаточный моментум `rb126`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_sel24 as S24  # noqa: E402


def mean_places_n(*xs):
    """Среднее перцентильных мест нескольких счётов среди бумаг с конечными ВСЕМИ значениями; остальные — −inf."""
    valid = np.all([np.isfinite(x) for x in xs], axis=0)
    r = np.full(len(xs[0]), -np.inf)
    r[valid] = np.mean([S20.pct_places(x, valid)[valid] for x in xs], axis=0)
    return r


def terms26(mk, pt, f):
    """Слагаемые ранга точки на пересмотре f (списком счётов по 17 бумагам)."""
    hh = S24.hh_scores(mk, f, pt.ch)
    if pt.cm == "c3":
        return [hh, SEL4.mom_scores(mk, f, 63), S19.resid_scores(mk, f, 126)]
    if pt.cm == "cq":
        return [hh, S19.resid_scores(mk, f, 126)]
    return [hh, SEL4.mom_scores(mk, f, pt.cr or 63)]


def scores26(mk, pt, f):
    """Счёт составного ранга точки P26 в день f."""
    return mean_places_n(*terms26(mk, pt, f))


def triple_match_c(mk, pt, ref, start=D.EVAL_START):
    """Доля месяцев пересмотра с start, в которых тройка ранга точки pt (до условия `a63`) совпадает с тройкой ранга ref (оба — точки с рангом `cel_sel25.scores25`); месяц, где в одном из рангов меньше трёх бумаг,
    не считается: {months, full}."""
    from cel_sel25 import scores25
    n, full, months = pt.o("top"), 0, 0
    for _, f in S16.first_sessions16(mk.cal["D"], "M").items():
        if np.datetime64(f, "D") < np.datetime64(start.date()):
            continue
        a, b = S16.ranking(scores25(mk, pt, f)), S16.ranking(scores25(mk, ref, f))
        if len(a) < n or len(b) < n:
            continue
        months, full = months + 1, full + (set(a[:n]) == set(b[:n]))
    return {"months": months, "full": full / months if months else 0.0}


if __name__ == "__main__":
    x = mean_places_n(np.array([1.0, 2.0, -np.inf]), np.array([3.0, 1.0, 5.0]))
    assert np.allclose(x[:2], [0.5, 0.5]) and np.isneginf(x[2]) and M.NT == 17
    print("OK")
