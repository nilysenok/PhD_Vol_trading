"""Т-009, Л61: правила круга 29 (CEL_KARTOCHKA.md, «Круг 29 — сетка разработки», объявлена 08.12.2026 до счёта) — только S4, основа S4w: ранг `chE` (Г60), преимущество бумаге с объявленным дивидендом `da` (Г61).
Основа на часовых барах (Г62, YC) отдельного кода не требует: состояния — `cel_run4.states` на барах точки (tf H1), канал `uDN50` — `cel_sel14.donchian_on` (на часовых барах старший бар = младший, `cel_sel11.last_lo_of_hi`).
Всё остальное — как в круге 25 (`cel_sel25`: пересмотр в первую сессию месяца, условие `a63`, три места, веса `wS50` | `wNu`, сумма весов ≤ 1 — проверка-утверждение `cel_sel12.check_leverage` в счёте позиций).
Только прошлое: ранг, условие и сведения о дивидендах — по данным ДО первой сессии периода пересмотра.

chE. Счёт = среднее трёх мест `ch63.63`, `ch126.63`, `ch189.63`; каждое место — как у круга 26 (`cel_sel26.mean_places_n`: среднее перцентильных мест близости к максимуму `hhA` и доходности за 63 сессии среди бумаг, у которых есть
  оба значения); в ранг входят только бумаги, у которых конечны все три счёта (у `hh189` нужна история 189 сессий); остальные — −inf. Второе прочтение (места трёх счётов пересчитываются внутри общего набора бумаг;
  плоское среднее шести мест) — не считалось.
da. Бумаге с объявленным дивидендом ранг повышается: к счёту `ch126` прибавляется BONUS = 2 (счёт лежит в [0; 1]) — бумаги группы стоят впереди остальных, внутри каждой группы порядок по `ch126`; бумага без счёта (−inf)
  остаётся вне ранга. Объявленный дивиденд на пересмотре f: событие свода (`cel_div.events_by_ticker`, как для `exd`), у которого дата объявления не позже последней сессии строго раньше f, а последний день с дивидендом
  (день отсечки, `cum`) строго позже f. Условие `a63` — для всех, как у основы. Второе прочтение (отсечка = дата реестра `record`; границы «позже» нестрого) — не считалось."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_sel26 as S26  # noqa: E402

WINDOWS = (63, 126, 189)
BONUS = 2.0                                                                          # счёт ранга лежит в [0; 1]: бумаги с объявленным дивидендом — впереди всех


def score_e(mk, f):
    """Счёт `chE` на пересмотре f: среднее трёх счётов `chA.63` (A = 63, 126, 189) по бумагам, у которых конечны все три; остальные — −inf."""
    xs = [S26.mean_places_n(S24.hh_scores(mk, f, w), SEL4.mom_scores(mk, f, 63)) for w in WINDOWS]
    valid = np.all([np.isfinite(x) for x in xs], axis=0)
    r = np.full(M.NT, -np.inf)
    r[valid] = np.mean([x[valid] for x in xs], axis=0)
    return r


def announced(ev, cal, f):
    """bool по 17 бумагам: на пересмотре f есть событие с датой объявления не позже последней сессии до f и днём отсечки (`cum`) строго позже f; нет сессии до f или нет события — нет."""
    out, i = np.zeros(M.NT, bool), SEL4.before(cal, f)
    if i < 0:
        return out
    prev, day = cal[i], np.datetime64(f, "D")
    for j, t in enumerate(D.TICKERS):
        e = ev.get(t)
        if e is not None:
            out[j] = bool(((e["announce"].values.astype("datetime64[D]") <= prev) & (e["cum"].values.astype("datetime64[D]") > day)).any())      # NaT в дате объявления — сравнение ложно
    return out


def scores29(mk, pt, f):
    """Счёт ранга точки P29 на пересмотре f: `chE` при pt.ce, иначе `ch126`; при pt.da — бумагам с объявленным дивидендом плюс BONUS."""
    if pt.ce:
        s = score_e(mk, f)
    else:
        s = S20.mean_places(S24.hh_scores(mk, f, 126), SEL4.mom_scores(mk, f, 63))
    if not pt.da:
        return s
    if mk.ev is None:
        raise ValueError("правило da: у рынка нет событий дивидендов (рынок построен не через cel_run9.Bundle)")
    return np.where(announced(mk.ev, mk.cal["D"], f), s + BONUS, s)


def review_days(mk, start=D.EVAL_START):
    """Первые сессии месяцев с start (пересмотры периода оценки)."""
    return [f for f in S16.first_sessions16(mk.cal["D"], "M").values() if f >= np.datetime64(start.date())]


def da_stats(mk, pt, start=D.EVAL_START):
    """Для точки с `da`: доля пересмотров периода оценки, на которых хоть у одной бумаги со счётом есть объявленный дивиденд (`any`), и доля, на которых набор первых n бумаг ранга изменился (`chg`)."""
    n, days = pt.o("top"), review_days(mk, start)
    plain, anyn, chg = replace(pt, da=0), 0, 0
    for f in days:
        s0, s1 = scores29(mk, plain, f), scores29(mk, pt, f)
        anyn += int((announced(mk.ev, mk.cal["D"], f) & np.isfinite(s0)).any())
        chg += int(set(S16.ranking(s0)[:n]) != set(S16.ranking(s1)[:n]))
    return {"da_any": anyn / len(days) if days else 0.0, "da_chg": chg / len(days) if days else 0.0}


def compose_share(mk, pt, ref, start=D.EVAL_START):
    """Доля пересмотров периода оценки, на которых состав мест (бумаги из первых n по рангу, прошедшие условие) точки pt совпадает с составом точки ref."""
    from cel_sel25 import review25
    _, f1, o1, k1 = review25(mk, pt)
    _, f2, o2, k2 = review25(mk, ref)
    s1, s2 = S16.selection_matrix(o1, k1, pt.o("top")), S16.selection_matrix(o2, k2, ref.o("top"))
    use = f1 >= np.datetime64(start.date())
    return float((s1 == s2).all(axis=1)[use].mean()) if use.any() else 0.0


if __name__ == "__main__":
    cal = np.arange("2020-01-01", "2020-03-01", dtype="datetime64[D]")
    import pandas as pd
    e = {"AFLT": pd.DataFrame({"announce": pd.to_datetime(["2020-01-10", None]), "cum": np.array(["2020-02-10", "2020-02-12"], "datetime64[D]")})}
    a = announced(e, cal, np.datetime64("2020-01-15"))
    assert a[D.TICKERS.index("AFLT")] and a.sum() == 1 and not announced(e, cal, np.datetime64("2020-02-10")).any() and not announced(e, cal, np.datetime64("2020-01-10")).any()
    print("OK")
