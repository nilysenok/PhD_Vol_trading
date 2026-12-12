"""Л14 (Т-003, круг 3): диагностика по замечанию проверяющего — предсказывают ли будущее именно лучшие по обучению наборы и где стоят цели 0,62 / 0,92
относительно всей сетки. Счёт пишет csv в docs/plany/trend/chest/krug3/; текст CHEST_KRUG3.md — chest_doc3.py из этих csv и реестра. Ничего не подбирается.
Сетка — как в разборе (CHEST_RAZBOR.md): сигнал × ВСЯ сетка управления риском, исполнение — первый элемент сетки (нейтральный), комиссия года Y 0,05 %,
комиссия обучения 0,40 %, окно обучения — с начала данных до 1 января Y (бар на стыке исключён), как у вариантов 1 и 11 (R-040, OB-040).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import a_sprav_lib as AS  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_razbor as RZ  # noqa: E402
import chest_run as CR  # noqa: E402
import chest_sel as CS  # noqa: E402

DIR = CL.OUT / "krug3"
TOPN = 10
HOWS = ("oracle", "q75")


def pick_sets(S_y, how):
    """Номер набора по каждому году (столбец S_y — годы 2022…2025): oracle — наибольший Шарп года Y (заглядывание); q75 — набор, чей Шарп года Y ближе всего
    к 75-му процентилю сетки года Y (np.quantile, линейная интерполяция; при равенстве — меньший номер)."""
    S = np.asarray(S_y, float)
    if how == "oracle":
        return S.argmax(axis=0)
    if how == "q75":
        return np.abs(S - np.quantile(S, 0.75, axis=0)).argmin(axis=0)
    raise ValueError(how)


def picked_positions(Pt, ys, idx):
    """Позиции портфеля одной бумаги: в году k — позиции набора idx[k] из матрицы (наборы × дни); смена набора на стыке лет платит комиссию через Δpos."""
    return np.concatenate([Pt[idx[k], a:b] for k, (a, b) in enumerate(ys)]).astype(float)


def top_pct(train, year_sh, k, topn=TOPN):
    """Средний процентиль Шарпа года Y (столбец k) у topn лучших по обучению наборов внутри всей сетки (процентиль — как в разборе: доля ниже + ½ равных)."""
    top = np.argsort(-np.asarray(train, float), kind="mergesort")[:topn]
    return float(np.mean([RZ.pct(year_sh[:, k], year_sh[j, k]) for j in top]))


def grid_diag(ctx, sid):
    """Вся сетка бумаги: Шарп обучения по годам, Шарп года Y и позиции выбора оракула / 75-го процентиля (как razbor.grid_one, без лишних сводок)."""
    swf, v4 = ctx.swf, ctx.v4
    W, yb = swf.WARMUP, lambda y: swf._year_bounds(ctx.dates, y)[0]  # noqa: E731
    i22, i26 = yb(2022), swf._year_bounds(ctx.dates, 2025)[1]
    ep0 = swf.expand_grid(v4.EXEC_GRID_DAILY)[0]
    P = np.array([ctx.exec_(sid, sp, ctx.bt(sid, sp, rm, i26), ep0).astype(np.float32)
                  for sp in swf.expand_grid(swf.SIGNAL_GRIDS[sid]) for rm in v4.TREND_RM_GRID_V4])
    lr = ctx.lr
    Pt, lt = P[:, i22:i26], lr[i22:i26]
    ys = RZ.year_idx(ctx, i22, i26)
    Nt = RZ.net_of(Pt, lt, RZ.COMM_T)
    S_y = np.stack([RZ.sharpe_rows(Nt[:, a:b]) for a, b in ys], axis=1)
    train = {Y: RZ.sharpe_rows(RZ.net_of(P[:, W:yb(Y) - 1], lr[W:yb(Y) - 1], RZ.COMM_S)) for Y in CL.YEARS}
    pk = {}
    for how in HOWS:
        pos = picked_positions(Pt, ys, pick_sets(S_y, how))
        pk[how] = (RZ.net_of(pos[None, :], lt, RZ.COMM_T)[0], np.abs(pos))
    return {"train": train, "year": S_y, "picked": pk, "dates": ctx.dates[i22:i26].values.astype("datetime64[ns]").astype("int64")}


def t_diag(ticker):
    ctx = CR.ctx_of(ticker)
    return ticker, {sid: grid_diag(ctx, sid) for sid in CS.SIDS}


def common_top(train_by_ticker, topn=TOPN):
    """Общие наборы (аналог OB-040 на всей сетке): наименьший средний ранг по бумагам Шарпа обучения (ранг 1 — наибольший Шарп) → индексы topn лучших."""
    mat = np.array([train_by_ticker[t] for t in sorted(train_by_ticker)]).T
    return np.argsort(CR.rank_stat(mat, "mean"), kind="mergesort")[:topn]


def pct_rows(res):
    """Строки таблицы процентилей: по каждой паре (стратегия, бумага, год) — у 10 лучших по обучению этой бумаги и у 10 общих наборов."""
    rows = []
    for sid in CS.SIDS:
        for k, Y in enumerate(CL.YEARS):
            com = common_top({t: res[t][sid]["train"][Y] for t in res})
            for t, r in sorted(res.items()):
                g = r[sid]
                rows.append({"strategy": sid, "ticker": t, "test_year": Y, "variant": "по бумаге", "pct_mean": top_pct(g["train"][Y], g["year"], k)})
                rows.append({"strategy": sid, "ticker": t, "test_year": Y, "variant": "общие (аналог OB-040)",
                             "pct_mean": float(np.mean([RZ.pct(g["year"][:, k], g["year"][j, k]) for j in com]))})
    return rows


def portfolio_rows(res):
    """Портфель ALL/EW (17 бумаг, комиссия 0,05 %, ставка диссертации, формулы разбора) у оракула и 75-го процентиля года Y."""
    daily = AS.load_daily()
    U = RZ.union_index(daily)
    kr = CL.kr_diss().reindex(U.union(CL.kr_diss().index)).ffill().reindex(U).bfill().to_numpy(float)
    cd, Ui, n, out = AI.cal_days(U), U.values.astype("datetime64[ns]").astype("int64"), len(res), []
    for sid in CS.SIDS:
        for how in HOWS:
            N, E = np.zeros(len(U)), np.zeros(len(U))
            for r in res.values():
                ix = np.searchsorted(Ui, r[sid]["dates"])
                N[ix] += r[sid]["picked"][how][0]
                E[ix] += r[sid]["picked"][how][1]
            exc, trd, ret = RZ.portfolio((N / n)[None, :], (E / n)[None, :], kr, cd)
            out.append({"strategy": sid, "variant": how, "sharpe_excess": float(exc[0]), "sharpe_trading": float(trd[0]), "ret": float(ret[0]),
                        "expo": float(E.mean() / n * 100)})
    return out


def run(workers=2):
    DIR.mkdir(parents=True, exist_ok=True)
    res = {}
    with CR.make_pool(workers) as pool:
        for ticker, r in pool.imap_unordered(t_diag, AS.TICKERS):
            res[ticker] = r
            print(ticker, "сетка посчитана", flush=True)
    pd.DataFrame(pct_rows(res)).to_csv(DIR / "pct_top10.csv", index=False)
    pd.DataFrame(portfolio_rows(res)).to_csv(DIR / "oracle.csv", index=False)
    return 0


if __name__ == "__main__":
    S = np.array([[1.0, 5.0], [3.0, 4.0], [2.0, 3.0], [0.0, 9.0], [4.0, 1.0]])
    assert list(pick_sets(S, "oracle")) == [4, 3] and list(pick_sets(S, "q75")) == [1, 0]          # 75-й процентиль столбцов: 3 (набор 1) и 5 (набор 0)
    print("OK")
