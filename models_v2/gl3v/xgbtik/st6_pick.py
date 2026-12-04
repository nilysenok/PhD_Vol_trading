"""Чистые функции листа Т-ступени-6 (карточка, запись 04.12.2026 18:03 «до счёта Т12, форма Т2в, Т11»): без чтения файлов.

pick_multi — общая точка (сетка, n_estimators) по кривым валидации ВСЕХ якорей 2017…Y: сначала среднее по бумагам внутри года,
затем среднее по годам с РАВНЫМИ весами (число строк года веса не задаёт). s2_pooled — дисперсия (ddof = 1) вневыборочных остатков
своей бумаги по валидационным годам якорей 2017…Y (форма Т2в). select_features — k признаков с наибольшим средним по бумагам total_gain.
"""
from __future__ import annotations

import numpy as np


def pick_multi(per_year: dict) -> tuple:
    """per_year: год якоря -> {"curves": {бумага: [[точка, n, QLIKE_вал], ...]}, "n_val": строк валидации года}.

    Возвращает (точка, n, средний QLIKE). Минимум среднего по годам от среднего по бумагам; ничья — меньшая точка, затем меньшее n.
    Наборы (точка, n) у всех бумаг и годов обязаны совпадать (иначе ValueError), значения — конечные.
    """
    if not per_year:
        raise ValueError("нет кривых")
    years = sorted(per_year)
    keys, means = None, []
    for y in years:
        maps = {t: {(int(i), int(n)): float(q) for i, n, q in c} for t, c in per_year[y]["curves"].items()}
        if not maps:
            raise ValueError(f"нет кривых года {y}")
        ks = sorted(next(iter(maps.values())))
        if any(sorted(m) != ks for m in maps.values()) or (keys is not None and ks != keys):
            raise ValueError("наборы (точка, n) различаются")
        keys = ks
        means.append([float(np.mean([m[k] for m in maps.values()])) for k in ks])
    w = np.ones(len(years))  # равные веса годов
    score = np.average(np.array(means), axis=0, weights=w)
    if not np.isfinite(score).all():
        raise ValueError("нечисловой QLIKE валидации в кривых")
    j = min(range(len(keys)), key=lambda i: (score[i], keys[i][0], keys[i][1]))
    return keys[j][0], keys[j][1], float(score[j])


def s2_pooled(resid: dict, ticker: str, year: int, first: int = 2017) -> float:
    """resid: (бумага, якорь) -> массив вневыборочных остатков ln RV − ŷ валидационного года якоря (строки с RV ≤ 0 уже исключены).

    Дисперсия (ddof = 1) остатков ЭТОЙ бумаги по якорям first…year включительно; не хватает якоря или < 2 наблюдений — ValueError.
    """
    parts = []
    for a in range(first, year + 1):
        if (ticker, a) not in resid:
            raise ValueError(f"нет остатков {ticker} якорь {a}")
        parts.append(np.asarray(resid[(ticker, a)], dtype=float))
    x = np.concatenate(parts)
    if len(x) < 2:
        raise ValueError(f"мало остатков {ticker} до якоря {year}")
    return float(np.var(x, ddof=1))


def select_features(gains: dict, cols: list, k: int) -> list:
    """gains: бумага -> {признак: total_gain} (нет признака в модели — 0). k признаков из cols с наибольшим средним по бумагам.

    Ничья — раньше в cols; результат — в порядке cols (не в порядке рейтинга).
    """
    if not 1 <= k <= len(cols):
        raise ValueError(f"k={k} вне 1…{len(cols)}")
    if not gains:
        raise ValueError("нет моделей для отбора")
    mean = {c: float(np.mean([g.get(c, 0.0) for g in gains.values()])) for c in cols}
    top = sorted(range(len(cols)), key=lambda i: (-mean[cols[i]], i))[:k]
    return [cols[i] for i in sorted(top)]
