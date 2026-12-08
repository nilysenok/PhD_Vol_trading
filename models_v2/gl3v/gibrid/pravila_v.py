"""Слои составного гибрида Г3 (Z06, лист Г, карточка К05): Д по рядам пула, ансамбль Э, слой В — множитель строк сессий выходного дня.

Порядок фиксирован: Г3 = В(Э(Д(пул))). Выбора правила нет; всё в прогнозе на дату d оценено по строкам с `tp` ≤ d (`smes.chislo_izvestnyh` — единственное
место решения «известно») и по признакам, известным на d.
- Д: к каждому ряду пула F = F⁰ + g² на строках гэпа дня цели (`pravila_d.d1`: уровни, строгое правило известности `div_s_*`).
- Э: геометрическое среднее восьми прогнозов правил пула (A2, P1, P2 ×4, P4 ×2) на исправленных рядах.
- В: ячейки (vyh_d, vyh_tp) ∈ {(1,0), (0,1), (1,1)}; множитель ячейки на дату d — среднее rv/f известных строк ячейки (вес строки 1/(P·n бумаги в ячейке),
  P — число бумаг с известными строками ячейки), стягивание m̂ = 1 + n/(n + 30)·(m − 1), n — число известных строк ячейки; общий для бумаг, окно расширяющееся;
  ячейка (0,0) и ячейка без известных строк не меняются.
"""
from __future__ import annotations

import numpy as np

from . import pravila_d as D, smes as S

K_STYAG = 30
YACHEJKI = ((1, 0), (0, 1), (1, 1))  # номер ячейки 1, 2, 3; 0 — (0,0), не меняется


def nomer_yacheyki(vyh_d, vyh_tp) -> np.ndarray:
    """Номер ячейки строки: 1 — (1,0), 2 — (0,1), 3 — (1,1), 0 — (0,0); признак не 0/1 или не число — отказ."""
    a, b = np.asarray(vyh_d, float), np.asarray(vyh_tp, float)
    if not (np.isin(a, (0.0, 1.0)).all() and np.isin(b, (0.0, 1.0)).all()):
        raise ValueError("vyh_d, vyh_tp: допустимы только 0 и 1")
    return np.select([(a == 1) & (b == 0), (a == 0) & (b == 1), (a == 1) & (b == 1)], [1, 2, 3], 0)


def sloj_d(F, gap, g2) -> np.ndarray:
    """Слой Д по всем рядам пула F (n, K): F + g² на строках гэпа (по столбцу; g² < 0 и нечисло — отказ, как в `pravila_d.d1`)."""
    F = np.asarray(F, float)
    return np.column_stack([D.d1(F[:, j], gap, g2) for j in range(F.shape[1])])


def ansambl(F) -> np.ndarray:
    """Э: геометрическое среднее прогнозов правил по столбцам (n, K) → (n,); прогноз ≤ 0 или нечисло — отказ."""
    F = np.asarray(F, float)
    if not (np.isfinite(F).all() and (F > 0).all()):
        raise ValueError("прогноз правила не число или ≤ 0")
    return np.exp(np.log(F).mean(axis=1))


def mnozhiteli(ti, date, tp, rv, f, yach, k: int = K_STYAG):
    """Слой В: множитель m̂ на строку (n,) и число известных строк ячейки на дату строки (n,). Вне ячеек 1 и 0.

    ti — номер бумаги (0…nt−1), date, tp — datetime64; строка известна на дату d строки, если её tp ≤ d."""
    ti, rv, f, yach = (np.asarray(x) for x in (ti, rv, f, yach))
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    if not ((rv > 0).all() and (f > 0).all() and np.isfinite(rv).all() and np.isfinite(f).all()):
        raise ValueError("rv и f должны быть конечными и > 0")
    nt = int(ti.max()) + 1 if len(ti) else 0
    m, nz = np.ones(len(rv)), np.zeros(len(rv), int)
    r = rv / f
    for c in (1, 2, 3):
        idx = np.flatnonzero(yach == c)
        if not len(idx):
            continue
        o = idx[np.argsort(tp[idx], kind="stable")]
        one = np.zeros((len(o) + 1, nt))
        one[np.arange(1, len(o) + 1), ti[o]] = 1.0
        N = np.cumsum(one, axis=0)
        Sr = np.cumsum(one * np.r_[0.0, r[o]][:, None], axis=0)
        cnt = S.chislo_izvestnyh(tp[o], date[idx])
        n_i, s_i = N[cnt], Sr[cnt]
        akt = n_i > 0
        P = akt.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            sred = np.where(P > 0, np.where(akt, s_i / np.maximum(n_i, 1.0), 0.0).sum(axis=1) / np.maximum(P, 1), 1.0)
        n = n_i.sum(axis=1)
        m[idx] = 1.0 + n / (n + k) * (sred - 1.0)
        nz[idx] = n.astype(int)
    return m, nz
