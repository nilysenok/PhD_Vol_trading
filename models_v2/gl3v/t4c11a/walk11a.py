"""Р7-K11A, K11A-1: проход деревьев под процедурой R с расширениями цикла 11А: сетка до 1600 деревьев, оператор S по бумаге, помесячная переоценка (карточка C11 h1, разд. 3).

Основа — `t4c10.walk10` (только чтение: `decide_mean`, `MIN_DATES`, `_year_rows`) и `t4c7.walk` (`closed`, `blocks_of`, `RSpec`, `m17`):
- точка (число деревьев n из сетки; n = 0 — g ≡ 0 — всегда в правиле, отдельной строкой не считается) выбирается 1 января Y по пулу t⁺ < 1.1.Y: три последних блока, T_b — пары с t⁺ раньше первой даты блока минус h сессий (`RSpec(embargo=h)` ЯВНО, № 99/228),
  правило `decide_mean` («≥ 2 из 3 блоков, из допущенных — наибольший средний выигрыш, ничья — меньше деревьев»); допущенных нет ⇒ g ≡ 0 (ln F = опора побитно); включение года — пул ≥ `MIN_DATES` дат;
- обучение — LightGBM `gamma`, `init_score` = ln опоры, параметры C10 (`form10.GBM_P`), 13 сырых признаков; g = clip(сумма деревьев, ±1,5) на первых n; S применяется И в блоках (на T_b), И в итоговых подгонках;
- итоговая подгонка: годовая — на всём пуле года (как C10); помесячная — для каждого календарного месяца M года Y заново на пуле t⁺ < 1-е число M (закрытые пары, не «закрыто + 1»), точка года не перевыбирается; январь = годовая подгонка.
Вложения: S выключен, годовая, сетка (50, 100, 200, 400) ⇒ `walk10.walk_g(kind="gbm")` побитно (HG C10); trees пуст или n = 0 везде ⇒ ln F = опора. Ничего не пишет."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c10 import form10 as F, walk10 as WK
from models_v2.gl3v.t4c11a import snorm11a as SN
from models_v2.gl3v.t4c7 import walk as W

MIN_DATES = WK.MIN_DATES
TREES = (200, 400, 800, 1600)             # n = 0 — неявная точка g ≡ 0 (в сетке карточки {0; 200; 400; 800; 1600})
TREES_C10 = F.TREES                       # (50, 100, 200, 400): сетка HG C10 — для вложения


def _check_grid(trees) -> None:
    if not trees or list(trees) != sorted(set(trees)) or min(trees) < 1:
        raise ValueError(f"сетка деревьев {tuple(trees)}: нужны различные целые ≥ 1 по возрастанию (n = 0 — неявная точка)")


def preds(X, tk, off, y, T, trees, S: bool) -> dict:
    """{n: ln F на всех строках}: обучение на строках T на max(trees), оценка на первых n деревьях; S — по бумаге на T (применённый ряд проверяется)."""
    bst = F.gbm_fit(X[T], y[T], F.weights(tk[T]), off[T], max(trees))
    out = {}
    for n in trees:
        g = F.gbm_g(bst, X, n)
        out[n] = off + (SN.s_op(g, tk, T) if S else g)
    return out


def _months(d, rows) -> list:
    m = np.asarray(d, "datetime64[ns]").astype("datetime64[M]")
    return sorted(set(m[rows]))


def walk_gbm(d, tp, tk, y, off, X, h: int, years, trees=TREES, S: bool = True, monthly: bool = True, min_dates: int = MIN_DATES) -> tuple:
    """-> (ln F на всех строках, [снимок года]); строки вне `years` и годы без точки — ln F = off побитно."""
    d, tp, tk, y, off, X = (np.asarray(a) for a in (d, tp, tk, y, off, X))
    d, tp = d.astype("datetime64[ns]"), tp.astype("datetime64[ns]")
    trees = tuple(int(n) for n in trees)
    _check_grid(trees)
    keys = tuple(1.0 / n for n in trees)                     # от сильного сжатия (мало деревьев) к слабому
    eta, snaps = off.astype(float).copy(), []
    for Y in years:
        P = W.closed(tp, np.datetime64(f"{Y}-01-01"))
        nd = len(np.unique(d[P]))
        snap = dict(year=int(Y), active=False, point=0.0, won=0, n_dates=nd, n_pairs=len(P), G={k: [] for k in keys}, monthly=bool(monthly), S=bool(S))
        snaps.append(snap)
        if nd < min_dates:
            continue
        snap["active"] = True
        for T, V in W.blocks_of(d, tp, P, W.RSpec(embargo=h)):
            base = W.m17(y[V], off[V], tk[V])
            out = preds(X, tk, off, y, T, trees, S)
            for k, n in zip(keys, trees):
                snap["G"][k].append(W.m17(y[V], out[n][V], tk[V]) - base)
        key, w = WK.decide_mean(snap["G"], keys, W.RSpec().rule_k)
        snap["won"] = int(w[key]) if key else 0
        if not key:
            continue
        n = trees[keys.index(key)]
        snap["point"] = float(n)
        te = WK._year_rows(d, Y)
        if not monthly:
            eta[te] = preds(X, tk, off, y, P, (n,), S)[n][te]
            continue
        mon = d.astype("datetime64[M]")
        for M in _months(d, te):
            rows = te & (mon == M)
            Tm = W.closed(tp, M.astype("datetime64[D]").astype("datetime64[ns]"))
            eta[rows] = preds(X, tk, off, y, Tm, (n,), S)[n][rows]
    return eta, snaps
