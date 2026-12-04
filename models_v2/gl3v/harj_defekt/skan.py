"""Скан всех бумаг шире порога ln 5: (а) правило, (б) топ-10 по |ln|, (в) кандидаты на корпоративные действия, (г) пропуски ≥ 10 торговых дней, (д) дни с RV > 50 медиан.
Каждая строка получает вывод по данным (сеть не используется): «дефект (корпоративное действие без корректировки)» / «рыночное движение» / «неясно» с доводом."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rule import LN5, moves

LN15, ROUND = float(np.log(1.5)), (2, 3, 4, 5, 10, 100, 1000)
TOL, MKT_LN, MKT_N, SAME_LN, SAME_N, REV, GAP_DAYS, SKIP, SPIKE, RV_MKT = 0.10, 0.15, 8, 0.05, 4, 0.15, 5, 10, 50, 10
V_DEF, V_MKT, V_UNK = "дефект (корпоративное действие без корректировки)", "рыночное движение", "неясно"
COLS = ["раздел", "бумага", "ранг", "дата", "дата_пред", "разрыв_дней", "цена_пред", "цена", "отношение", "rv_дня", "rv_к_медиане", "круглый_коэф", "рыночный_день",
        "одновременно_бумаг", "возврат_цены", "уровень_после_к_до", "пропущено_дней", "вывод", "довод"]


def round_coef(ratio: float) -> int | None:
    """Круглый коэффициент (2, 3, 4, 5, 10, 100, 1000 или обратный, отрицательное значение = обратный), если отношение цен в пределах 10 % от него."""
    for c in ROUND:
        if abs(ratio / c - 1) <= TOL:
            return c
        if abs(ratio * c - 1) <= TOL:
            return -c
    return None


def market_dates(m: pd.DataFrame) -> set:
    """Рыночные даты: ≥ 8 бумаг (из 17) с |ln| > 0,15 в один день."""
    n = (m["lnr"].abs() > MKT_LN).groupby(m["date"]).sum()
    return set(n.index[n >= MKT_N])


def co_moves(m: pd.DataFrame) -> dict:
    """Таблицы (дата × бумага): ln отношения цен и RV дня в медианах бумаги."""
    x = m.assign(rvx=m["rv"] / m.groupby("ticker")["rv"].transform("median"))
    return {"lnr": x.pivot(index="date", columns="ticker", values="lnr"), "rvx": x.pivot(index="date", columns="ticker", values="rvx")}


def evidence(p: pd.DataFrame, m: pd.DataFrame, i: int, mkt: set, piv: dict) -> dict:
    """Довод по строке i таблицы `m`: круглый коэффициент, одновременное движение других бумаг (цена и RV > 10 медиан), возврат цены в 5 следующих строках (±15 %), уровень 5 строк после / 5 до."""
    r = m.iloc[i]
    same = piv["lnr"].loc[r["date"]].drop(r["ticker"])
    n_same = int(((np.sign(same) == np.sign(r["lnr"])) & (same.abs() > SAME_LN)).sum())
    n_rv = int((piv["rvx"].loc[r["date"]].drop(r["ticker"]) > RV_MKT).sum())
    g = p[p["ticker"] == r["ticker"]].reset_index(drop=True)
    pos = int(np.flatnonzero(g["date"].to_numpy() == r["date"].to_datetime64())[0])
    nxt, pre, post = g["close"].iloc[pos + 1:pos + 6], g["close"].iloc[max(0, pos - 5):pos], g["close"].iloc[pos:pos + 5]
    back = bool(len(nxt) and (np.abs(np.log(nxt / r["prev_close"])) < REV).any())
    lvl = float(post.median() / pre.median()) if len(pre) and len(post) else np.nan
    return {"coef": round_coef(float(np.exp(r["lnr"]))), "mkt": r["date"] in mkt, "n_same": n_same, "n_rv": n_rv, "back": back, "lvl": lvl}


def verdict(r: pd.Series, e: dict) -> tuple[str, str]:
    """Вывод и довод. Порядок: правило ln 5 → дефект; рыночный день или ≥ 4 бумаг двигались так же → рыночное; круглый коэффициент, цена не вернулась, уровень сохранился → дефект; иначе неясно."""
    ratio = float(np.exp(r["lnr"]))
    base = f"×{ratio:.4g}, разрыв {int(r['gap']) if pd.notna(r['gap']) else '-'} дн."
    stay = bool(pd.notna(e["lvl"]) and abs(np.log(e["lvl"]) - r["lnr"]) < 0.25)
    if abs(r["lnr"]) > LN5:
        return V_DEF, f"{base}; правило ln 5; уровень после/до ×{e['lvl']:.3g}"
    if e["mkt"]:
        return V_MKT, f"{base}; рыночная дата (≥ {MKT_N} бумаг с |ln| > {MKT_LN})"
    if e["n_same"] >= SAME_N:
        return V_MKT, f"{base}; ещё {e['n_same']} бумаг в тот же день в ту же сторону (> {SAME_LN:.0%})"
    if e["n_rv"] >= SAME_N:
        return V_MKT, f"{base}; ещё {e['n_rv']} бумаг в тот же день с RV > {RV_MKT} медиан (общий всплеск)"
    if e["coef"] is not None and not e["back"] and stay:
        return V_DEF, f"{base}; близко к круглому коэффициенту {e['coef']}, цена не вернулась за 5 строк, уровень после/до ×{e['lvl']:.3g}, одновременно {e['n_same']}"
    if e["coef"] is None and abs(r["lnr"]) < SAME_LN * 2:
        return V_UNK, f"{base}; цена закрытия почти не изменилась, всплеск RV внутри дня; другие бумаги в этот день спокойны (одновременно {e['n_same']}, RV-всплесков {e['n_rv']})"
    why = "цена вернулась в пределах 15 % за 5 строк" if e["back"] else ("уровень после/до ×%.3g" % e["lvl"] if pd.notna(e["lvl"]) else "нет строк после")
    return V_UNK, f"{base}; не круглый коэффициент и не рыночное движение" if e["coef"] is None else f"{base}; коэффициент {e['coef']}, но {why}"


def _row(sect: str, p, m, i, mkt, piv, med, rank="", skip="") -> dict:
    r, e = m.iloc[i], evidence(p, m, i, mkt, piv)
    v, d = verdict(r, e)
    return {"раздел": sect, "бумага": r["ticker"], "ранг": rank, "дата": r["date"].date(), "дата_пред": r["prev_date"].date() if pd.notna(r["prev_date"]) else "", "разрыв_дней": r["gap"],
            "цена_пред": r["prev_close"], "цена": r["close"], "отношение": float(np.exp(r["lnr"])), "rv_дня": r["rv"], "rv_к_медиане": r["rv"] / med[r["ticker"]] if med[r["ticker"]] > 0 else np.nan, "круглый_коэф": e["coef"] or "",
            "рыночный_день": e["mkt"], "одновременно_бумаг": e["n_same"], "возврат_цены": e["back"], "уровень_после_к_до": e["lvl"], "пропущено_дней": skip, "вывод": v, "довод": d}


def gaps(p: pd.DataFrame, m: pd.DataFrame) -> list:
    """Пропуски: число дат общего календаря (объединение дат всех бумаг) строго между соседними строками бумаги ≥ 10; пары (индекс строки после пропуска в `m`, число дат)."""
    cal = np.sort(p["date"].unique())
    pos = np.searchsorted(cal, m["date"].to_numpy())
    pp = np.searchsorted(cal, m["prev_date"].to_numpy())
    miss = np.where(m["prev_date"].notna(), pos - pp - 1, 0)
    return [(int(i), int(miss[i])) for i in np.flatnonzero(miss >= SKIP)]


def scan(p: pd.DataFrame) -> pd.DataFrame:
    """Все разделы скана в одной таблице `COLS`."""
    m = moves(p)
    mkt, piv = market_dates(m), co_moves(m)
    med = p.groupby("ticker")["rv"].median()
    rows = [_row("а", p, m, i, mkt, piv, med) for i in m.index[m["lnr"].abs() > LN5]]
    a = m["lnr"].abs()
    for t, g in m.groupby("ticker", sort=False):
        top = g.assign(a=a[g.index]).sort_values(["a", "date"], ascending=[False, True], kind="stable").head(10)
        rows += [_row("б", p, m, i, mkt, piv, med, rank=k + 1) for k, i in enumerate(top.index)]
    cand = (a > LN15) & (m["gap"] >= GAP_DAYS) | ((a > 0) & (m["lnr"].map(lambda x: round_coef(float(np.exp(x))) is not None if pd.notna(x) else False)))
    rows += [_row("в", p, m, i, mkt, piv, med) for i in m.index[cand & ~m["date"].isin(mkt)]]
    rows += [_row("г", p, m, i, mkt, piv, med, skip=k) for i, k in gaps(p, m)]
    sp = m["rv"] > SPIKE * m["ticker"].map(med)
    rows += [_row("д", p, m, i, mkt, piv, med) for i in m.index[sp & m["lnr"].notna()]]
    return pd.DataFrame(rows, columns=COLS)
