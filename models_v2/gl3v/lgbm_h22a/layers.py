"""Слои «срез» и «пол» и PIT-выбор параметров: чистые функции над массивами, файлов не читают.

PIT: параметр даты d выбирается только по парам, чья цель известна к d (t⁺ ≤ d): `closed_index`.
Вложение: w = 0 и κ = 0 возвращают входной прогноз побитно (без exp(ln f)).
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.common import evalq

MINP = 60  # меньше закрытых пар — слои выключены
MINB = 12  # меньше 12 бумаг с якорем на дате — срез на дате выключен (H22-5)
GK = (0.0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 2.0)  # сетка κ пола (карточки H22-2, H22-4)
GW = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)  # сетка w среза: «0; 0,125; …; 1» буквально (карточки H22-2, H22-5)
GW_DIAG = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0)  # сетка диагностики (без 0,875): только строка устойчивости


def closed_index(date: np.ndarray, tp: np.ndarray):
    """Порядок строк по дате цели t⁺ и число закрытых к каждой дате пар (t⁺ ≤ d)."""
    o = np.argsort(tp, kind="stable")
    return o, np.searchsorted(tp[o], date, side="right")


class Pairs:
    """Закрытые пары: накопленные суммы потерь по парам с t⁺ ≤ d для строки с датой d."""

    def __init__(self, date: np.ndarray, tp: np.ndarray, y: np.ndarray):
        self.o, self.n = closed_index(date, tp)
        self.y = np.asarray(y, float)

    def csum(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(np.asarray(x, float)[self.o])])[self.n]


def pit(pr: Pairs, make, grid, default: float = 0.0) -> np.ndarray:
    """Значение из сетки с минимумом суммы QLIKE закрытых пар (ничья — меньшее); меньше MINP пар — default."""
    C = np.column_stack([pr.csum(evalq.qlike(pr.y, make(v))) for v in grid])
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
    """Срез: ln F = ln f + w·[(la − среднее la) − (ln f − среднее ln f)] на бумагах даты с конечным якорем (их ≥ MINB).

    Рыночная часть (среднее ln F по бумагам с якорем) не меняется; остальные бумаги и w = 0 — f без изменений (побитно).
    """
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
    """S1 пол, S2 срез, S3 срез → пол над рядом f; параметры PIT — на самом ряде f (не по другому)."""
    s1, k1 = floor_pit(pr, f, g)
    s2, w2 = slice_pit(pr, dt, f, la)
    s3, k3 = floor_pit(pr, s2, g)
    return {"S1": s1, "S2": s2, "S3": s3, "k1": k1, "w2": w2, "k3": k3}
