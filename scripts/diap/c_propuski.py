"""Ц13в: пропуски входа (контракт C_KONTRAKT_DOP4.md, разделы 2, 3 и 12; раздел 12 главнее).

maska_indeksa(bary, porog_pct=None, rost_pct=None) -> bool[len(bary)]: вход разрешён, только если 100·ind_izm > porog_pct (когда задан)
  и 100·ind_izm < rost_pct (когда задан); равенство и NaN — пропуск. Столбца `ind_izm` нет — OtkazVarianta.
pered_pereryvom(dni, g) -> bool по дням общего календаря K = rynok["dni"]: истинно, если следующий день K не раньше d + g календарных
  дней; у последнего дня K — истинно при любом g. Цены, объёмы и индекс не читаются.
zapret_pered_pereryvom(b, pered, e) -> bool по барам решения: бар исполнения e(i) лежит в дне с `pered` (e(i) = n — бара нет, не запрет).
Только запрет входа: событие снимается, не переносится; позиции, открытые раньше, не трогаются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from c_variant import OtkazVarianta


def maska_indeksa(bary, porog_pct=None, rost_pct=None):
    """Маска баров, на которых вход допустим по изменению индекса `ind_izm` (доля); строго внутри (порог, рост)."""
    if "ind_izm" not in bary:
        raise OtkazVarianta("propusk_indeks: в bary нет столбца ind_izm (индекс не загружен)")
    izm = 100.0 * bary["ind_izm"].to_numpy(np.float64)
    ok = np.ones(len(izm), bool)
    with np.errstate(invalid="ignore"):
        if porog_pct is not None:
            ok &= izm > porog_pct  # NaN -> False
        if rost_pct is not None:
            ok &= izm < rost_pct
    return ok


def pered_pereryvom(dni, g):
    """Истинно у дня d общего календаря, если следующий день K — не раньше d + g календарных дней; у последнего дня — истинно."""
    d = pd.DatetimeIndex(dni).normalize()
    pered = np.ones(len(d), bool)
    if len(d) > 1:
        pered[:-1] = (d[1:] - d[:-1]).days.to_numpy() >= g
    return pered


def zapret_pered_pereryvom(b, pered, e):
    """Бары решения, чьё исполнение входа (бар `e[i]`, n — нет бара) лежит в дне с `pered`; день бара — по `i_dnya` (индекс в K)."""
    return np.append(pered[b["i_dnya"].to_numpy(np.int64)], False)[e]


if __name__ == "__main__":
    k = pd.to_datetime(["2021-03-04", "2021-03-05", "2021-03-08", "2021-03-09"])  # чт, пт, пн, вт
    assert list(pered_pereryvom(k, 2)) == [False, True, False, True]
    assert list(pered_pereryvom(k, 3)) == [False, True, False, True] and list(pered_pereryvom(k, 4)) == [False, False, False, True]
    print("c_propuski: самопроверка пройдена")
