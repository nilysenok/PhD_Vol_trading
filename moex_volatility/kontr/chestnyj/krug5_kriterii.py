"""K10: критерии круга 5 (Z01–Z09) — чистые функции по массивам, без куба. Определения — KRUG_5_opredeleniya.md.

Дневные (Z01, Z02): net (K, T) — чистые дневные доходности комбинаций на строках окна. Годовые (Z03–Z09): ячейки окна (K, L) — число строк n, сумма S, сумма квадратов S2 по
календарным годам окна (в последнем году без последней сессии). Все функции возвращают оценку «больше — лучше» (K,); «в конец» — −∞; кроме `srednij_rang` (средний ранг:
меньше — лучше). Значения округлены до 9 знаков (шум вычитания последней строки 1e-16 не должен решать ничьи); ничьи решает вызывающий — по меньшему индексу.
"""
import numpy as np

from . import krug_okno as ko, tri_ispolneniya as isp

EPS = ko.EPS_GOD
BPY = 252


def _r(x):
    return np.round(x, 9)


def sortino(net):
    """Z01: mean(r) / √(Σ min(r, 0)² / T) по ВСЕМ T дням окна (нисходящее отклонение при пороге 0). Отрицательных дней нет: +∞ при mean > 0, иначе 0."""
    net = np.asarray(net, float)
    T = net.shape[1]
    mean = net.sum(axis=1) / T
    down = np.sqrt((np.minimum(net, 0.0) ** 2).sum(axis=1) / T)
    ok = down > 0
    out = np.where(ok, mean / np.where(ok, down, 1.0), np.where(mean > EPS, np.inf, 0.0))
    return _r(out)


def prosadka(net):
    """Наибольшая просадка окна (≤ 0): накопленная сумма net, пик внутри окна, без начального нуля (как `krug_okno.prosadka_i_ekspoziciya`)."""
    cum = np.cumsum(np.asarray(net, float), axis=1)
    return (cum - np.maximum.accumulate(cum, axis=1)).min(axis=1)


def kalmar(net):
    """Z02: сумма net окна / |наибольшая просадка|; без просадки (|dd| ≤ 1e-12) или с суммой ≤ 1e-12 — «в конец» (−∞)."""
    net = np.asarray(net, float)
    s, dd = net.sum(axis=1), prosadka(net)
    ok = (s > EPS) & (dd < -EPS)
    out = np.full(len(s), -np.inf)
    out[ok] = _r(s[ok] / -dd[ok])
    return out


def t_godov(S):
    """Z03: mean / std (ddof = 1) годовых сумм; лет меньше трёх или std ≤ 1e-12 — «в конец»."""
    S = np.asarray(S, float)
    out = np.full(S.shape[0], -np.inf)
    if S.shape[1] < 3:
        return out
    sd = S.std(axis=1, ddof=1)
    ok = sd > EPS
    out[ok] = _r(S.mean(axis=1)[ok] / sd[ok])
    return out


def dolya_let(S):
    """Z04 (главный ключ): доля лет с годовой суммой > 1e-12 (год без позиции — не прибыльный). Ничья — Шарп окна, затем индекс (решает вызывающий)."""
    return (np.asarray(S, float) > EPS).mean(axis=1)


def godovye_sharpe(n, S, S2):
    """(K, L) годовые Шарпы (округлены); нулевой разброс — 0."""
    return _r(isp.sharpe_iz_summ(n, S, S2))


def mediana_sharpe(n, S, S2):
    """Z05: медиана годовых Шарпов окна (чётное число лет — среднее двух средних; год без сделок даёт 0)."""
    return _r(np.median(isp.sharpe_iz_summ(n, S, S2), axis=1))


def hudshij_god(S):
    """Z06: наименьшая годовая сумма окна (максимин)."""
    return _r(np.asarray(S, float).min(axis=1))


def vtoraya_polovina(n, S, S2):
    """Z07: Шарп по сумме ячеек последних ⌈L/2⌉ лет окна (нечётное число лет — большая половина)."""
    h = (np.asarray(S).shape[1] + 1) // 2
    return _r(isp.sharpe_iz_summ(*(np.asarray(x, float)[:, -h:].sum(axis=1) for x in (n, S, S2))))


def vesa_let(gody, god):
    """Z08: вес года y = 2^(−(Y−1−y)/2): вдвое каждые 2 года назад от Y−1 (Y−1 → 1; Y−3 → 0,5)."""
    return 2.0 ** (-(god - 1 - np.asarray(gody, float)) / 2.0)


def ves_let(n, S, S2, vesa):
    """Z08: Шарп с весами лет по сумме ячеек: W = Σ w·n, A = Σ w·S, B = Σ w·S2; `sharpe_iz_summ(W, A, B)` (частотные веса, ddof = 1 по W)."""
    w = np.asarray(vesa, float)
    W, A, B = ((np.asarray(x, float) * w).sum(axis=1) for x in (n, S, S2))
    return _r(isp.sharpe_iz_summ(W, A, B))


def srednij_rang(n, S, S2):
    """Z09: средний по годам окна ранг комбинации по годовому Шарпу (1 = лучший; ничьи внутри года — меньший индекс); меньше — лучше."""
    sh = godovye_sharpe(n, S, S2)
    K, L = sh.shape
    summa = np.zeros(K)
    for j in range(L):
        rang = np.empty(K)
        rang[np.argsort(-sh[:, j], kind="stable")] = np.arange(1, K + 1)
        summa += rang
    return summa / L


def top(klyuchi, n=50):
    """n лучших индексов по ключам (первый ключ главный; «меньше — лучше»); ничья по всем ключам — меньший индекс."""
    for k in klyuchi:
        if np.isnan(k).any():
            raise ValueError("NaN в ключе ранжирования")
    return np.lexsort((np.arange(len(klyuchi[0])), *reversed(klyuchi)))[:n]
