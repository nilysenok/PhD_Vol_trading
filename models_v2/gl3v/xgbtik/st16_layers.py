"""Слои уровня Т19п / Т19с / Т19сп (круг 7, лист Л2): пол H22-4, срез H22-5, срез → пол H22-2. Определения перенесены ДОСЛОВНО из `gl3-v-lgbm`
(`models_v2/gl3v/lgbm_h22a/{layers,anchors}.py`, по карточкам `docs/plany/lgbm/gipotezy_h22/H22-{4,5,2}.md`): якоря g504 (геометрическое среднее RV за 504 сессии бумаги,
не меньше 126 наблюдений) и m252 (среднее RV за 252 сессии, не меньше 126), сетки κ и w, MINP = 60 закрытых пар, MINB = 12 бумаг с якорем на дате. Параметры под ряд XGBoost не подбираются.

Закрытая пара для даты d — пара, чья дата цели t⁺ ≤ d (`closed_index`); параметр слоя даты d выбирается по сумме QLIKE закрытых пар; при < MINP пар слои выключены (w = 0, κ = 0),
прогноз входа возвращается побитно. Единственное отличие от кода ветки (↺): пара с фактом RV ≤ 0 даёт потерю 0 (как `evalq.align`, который такие строки исключает); в ветке такие строки
отфильтровывались заранее. Чистые функции над массивами, файлов не читают.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MINP = 60
MINB = 12
GK = (0.0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 2.0)  # сетка κ пола (H22-2, H22-4)
GW = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)  # сетка w среза (H22-2, H22-5)
WIN_M, WIN_G, MINOBS = 252, 504, 126


def roll_anchors(P: pd.DataFrame) -> pd.DataFrame:
    """P: date, ticker, rv. Копия по (бумага, дата) со столбцами am (среднее RV за WIN_M сессий) и ag (геометрическое за WIN_G); окно заканчивается строкой d."""
    P = P[["date", "ticker", "rv"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = P.groupby("ticker", sort=False)
    P["am"] = g["rv"].transform(lambda s: s.rolling(WIN_M, min_periods=MINOBS).mean())
    P["_lr"] = np.log(P["rv"].where(P["rv"] > 0))
    P["ag"] = np.exp(P.groupby("ticker", sort=False)["_lr"].transform(lambda s: s.rolling(WIN_G, min_periods=MINOBS).mean()))
    return P.drop(columns="_lr")


def qlike(rv, f) -> np.ndarray:
    """r − ln r − 1, r = rv / f; пара с rv ≤ 0 — потеря 0 (исключена, как в evalq.align)."""
    rv, f = np.asarray(rv, float), np.asarray(f, float)
    ok = rv > 0
    r = np.where(ok, rv, 1.0) / f
    return np.where(ok, r - np.log(r) - 1.0, 0.0)


def closed_index(date: np.ndarray, tp: np.ndarray):
    """Порядок строк по дате цели t⁺ и число закрытых к каждой дате пар (t⁺ ≤ d)."""
    o = np.argsort(tp, kind="stable")
    return o, np.searchsorted(tp[o], date, side="right")


class Pairs:
    """Накопленные суммы потерь по парам с t⁺ ≤ d для строки с датой d."""

    def __init__(self, date: np.ndarray, tp: np.ndarray, y: np.ndarray):
        self.o, self.n = closed_index(date, tp)
        self.y = np.asarray(y, float)

    def csum(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(np.asarray(x, float)[self.o])])[self.n]


def pit(pr: Pairs, make, grid, default: float = 0.0) -> np.ndarray:
    """Значение из сетки с минимумом суммы QLIKE закрытых пар (ничья — меньшее, порядок сетки); меньше MINP пар — default."""
    C = np.column_stack([pr.csum(qlike(pr.y, make(v))) for v in grid])
    return np.where(pr.n >= MINP, np.array(grid, float)[np.argmin(C, axis=1)], default)


class Dates:
    """Номера дат строк: срез считается внутри даты."""

    def __init__(self, date: np.ndarray):
        self.codes = np.unique(np.asarray(date), return_inverse=True)[1]
        self.k = int(self.codes.max()) + 1


def _mean_by_date(dt: Dates, x: np.ndarray, fin: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    s = np.bincount(dt.codes, weights=np.where(fin, x, 0.0), minlength=dt.k)
    return (s / np.maximum(cnt, 1))[dt.codes]


def xs(f: np.ndarray, la: np.ndarray, w, dt: Dates) -> np.ndarray:
    """Срез: ln F = ln f + w·[(la − среднее la) − (ln f − среднее ln f)] на бумагах даты с конечным якорем (их ≥ MINB); среднее ln F по ним не меняется; остальные и w = 0 — f побитно."""
    f, la = np.asarray(f, float), np.asarray(la, float)
    w = np.broadcast_to(np.asarray(w, float), f.shape)
    lf, fin = np.log(f), np.isfinite(la)
    cnt = np.bincount(dt.codes, weights=fin.astype(float), minlength=dt.k)
    mk, ma = _mean_by_date(dt, lf, fin, cnt), _mean_by_date(dt, la, fin, cnt)
    on = fin & (cnt[dt.codes] >= MINB) & (w != 0)
    with np.errstate(invalid="ignore"):
        lo = lf + w * ((la - ma) - (lf - mk))
    return np.where(on, np.exp(lo), f)


def floor(f: np.ndarray, k, g: np.ndarray) -> np.ndarray:
    """Пол: max(f, κ·g); g без значения — 0 (пол не действует); κ = 0 даёт f побитно."""
    return np.maximum(np.asarray(f, float), np.asarray(k, float) * np.nan_to_num(np.asarray(g, float), nan=0.0))


def slice_pit(pr: Pairs, dt: Dates, f: np.ndarray, la: np.ndarray, grid=GW):
    w = pit(pr, lambda v: xs(f, la, v, dt), grid)
    return xs(f, la, w, dt), w


def floor_pit(pr: Pairs, f: np.ndarray, g: np.ndarray, grid=GK):
    k = pit(pr, lambda v: floor(f, v, g), grid)
    return floor(f, k, g), k


def three_stages(pr: Pairs, dt: Dates, f: np.ndarray, la: np.ndarray, g: np.ndarray) -> dict:
    """S1 пол (Т19п), S2 срез (Т19с), S3 срез → пол (Т19сп) над рядом f; параметры PIT — на самом ряде f (S3: пол — на выходе среза)."""
    s1, k1 = floor_pit(pr, f, g)
    s2, w2 = slice_pit(pr, dt, f, la)
    s3, k3 = floor_pit(pr, s2, g)
    return {"S1": s1, "S2": s2, "S3": s3, "k1": k1, "w2": w2, "k3": k3}
