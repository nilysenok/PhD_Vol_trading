"""Т-009, Л59: правила круга 27 (CEL_KARTOCHKA.md, «Круг 27 — сетка разработки», объявлена 08.12.2026 до счёта) — только S4, основа S4w. Всё остальное — как в круге 25 / 26 (`cel_sel25`: состояния основы, пересмотр в
первую сессию месяца, веса `wS50` — 1/k по k занятым местам, не больше 50 %; сумма весов ≤ 1 — проверка-утверждение `cel_sel12.check_leverage` в счёте позиций). Точка P27 идёт через `cel_sel25.positions25`;
счёт ранга и условие `nP` берутся здесь (`cel_sel25.scores25` и `review25` передают точки с `pw` и `nq` сюда).

top2 / top4 — число мест `pt.o("top")` (в точке P27 — поле `opts`); отдельного кода не требуют.
a126 — окно условия `a` (`pt.la` = 126): доходность за 126 сессий выше накопленной ставки (`cel_sel4.abs_flags`).
nP. Бумага допускается на пересмотре, только если закрытие последней сессии строго раньше первой сессии периода ≥ P % наибольшего закрытия за 126 сессий по ту же сессию включительно (`cel_sel24.hh_scores` ≥ P / 100;
  история короче 126 сессий или нет бумаги — не допускается). Проверка — один раз, на пересмотре: бумага, опустившаяся ниже порога в течение месяца, место сохраняет; не прошедшая бумага не заменяется следующей по рангу
  (как при `a63`: ранг берёт первые n бумаг, затем условие).
p67 / p33. Счёт = w × место по `hh126` + (1 − w) × место по доходности за 63 сессии, w = 2/3 (`p67`) | 1/3 (`p33`); место — как у составного ранга (`cel_sel20.pct_places`) среди бумаг, у которых есть ОБА значения; остальные — −inf."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_sel24 as S24  # noqa: E402

HH_WIN = 126
SHARE = {67: 2 / 3, 33: 1 / 3}                                                       # вес места по `hh126` в составном ранге


def scores27(mk, pt, f):
    """Счёт ранга `ch126pXX` в день f: взвешенная сумма мест `hh126` (вес w) и доходности за 63 сессии (вес 1 − w) среди бумаг с обоими значениями; остальные — −inf."""
    w, hh, mom = SHARE[pt.pw], S24.hh_scores(mk, f, pt.ch), SEL4.mom_scores(mk, f, 63)
    valid = np.isfinite(hh) & np.isfinite(mom)
    r = np.full(len(hh), -np.inf)
    r[valid] = w * S20.pct_places(hh, valid)[valid] + (1 - w) * S20.pct_places(mom, valid)[valid]
    return r


def near_ok(mk, f, p):
    """Условие `nP` на пересмотре f: закрытие последней сессии до f / наибольшее закрытие за 126 сессий по неё включительно ≥ p / 100 (bool по 17 бумагам)."""
    return S24.hh_scores(mk, f, HH_WIN) >= p / 100


def empty_share(mk, pt, cache=None, start=D.EVAL_START):
    """Доля пересмотров с start, на которых занято меньше n мест (ранг дал меньше n бумаг или бумага не прошла условие): места остаются пустыми."""
    from cel_sel25 import review25
    _, firsts, order, ok = review25(mk, pt)
    cnt = S16.selection_matrix(order, ok, pt.o("top")).sum(axis=1)[firsts >= np.datetime64(start.date())]
    return float((cnt < pt.o("top")).mean()) if len(cnt) else 0.0


if __name__ == "__main__":
    x = np.array([1.0, 2.0, 3.0, -np.inf])
    assert M.NT == 17 and np.isneginf(np.full(3, -np.inf)).all() and (S20.pct_places(x, np.isfinite(x))[:3] == [0, 0.5, 1]).all()
    print("OK")
