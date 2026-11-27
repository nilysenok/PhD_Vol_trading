"""Известный ответ для дополнений М17 (Р2-B): «без выходных», окно 24.02–24.03.2022, строгий dev, общий набор ключей. Вызывается из `m17.check_known`."""
from __future__ import annotations

from fractions import Fraction as F

import pandas as pd

DATES = ("2022-02-23", "2022-02-24", "2022-03-12", "2022-03-24", "2022-03-25", "2022-03-26")  # ср; чт (окно); сб (окно); чт (последний день окна); пт; сб
WEEKEND, WINDOW = {2, 5}, {1, 2, 3}  # номера дат


def _v(k: int, j: int) -> F:
    return F(k + 1, 10) + F(7 * j * j + 3 * j, 100)


def _mean(js) -> float:
    return float(sum(_v(k, j) for k in range(17) for j in js) / (17 * len(js)))


def _L(skip: tuple = ()) -> pd.DataFrame:
    rows = [(pd.Timestamp(d), f"T{k:02d}", 1.0, 2022, float(_v(k, j))) for j, d in enumerate(DATES) for k in range(17) if (k, j) not in skip]
    return pd.DataFrame(rows, columns=["date", "ticker", "rv", "year", "a"])


def known(ok) -> None:  # xtask: длинная — линейный перечень проверок известного ответа, каждая — одна строка ok()
    from . import evalq, m17_extra, m17_seven
    close = lambda a, b: abs(float(a) - float(b)) < 1e-12  # noqa: E731
    c = m17_extra.extra_cols(_L(), (2022,))
    allj, nowk = range(6), [j for j in range(6) if j not in WEEKEND]
    ok(c["n_weekend"] == 17 * len(WEEKEND) and close(c["M17_no_weekend"], _mean(nowk)) and not close(c["M17_no_weekend"], _mean(allj)),
       f"без сессий выходного дня: исключено {c['n_weekend']} строк, М17 {c['M17_no_weekend']:.6f} = ручному (суббота окна и суббота вне окна)")
    ok(c["n_crisis_win"] == 17 * len(WINDOW) and close(c["crisis_win_only"], _mean(sorted(WINDOW))) and close(c["crisis_win_drop"], _mean([j for j in allj if j not in WINDOW])),
       "окно 24.02–24.03.2022: границы включены (24.02 и 24.03), 23.02 и 25.03 вне окна; «без окна» и «только окно» = ручному")
    ok(m17_extra.extra_cols(_L().drop(columns="date"), (2022,)) == {}, "кадр без даты — дополнительных столбцов нет (без молчаливой подмены)")
    c16 = m17_extra.extra_cols(_L(skip=tuple((16, j) for j in WINDOW)), (2022,))
    ok(c16["crisis_win_only"] != c16["crisis_win_only"], "в окне нет одной бумаги: «только окно» — NaN (16 бумаг), не среднее по 16")
    m17_extra._KEYS[-1] = pd.MultiIndex.from_frame(_L()[["date", "ticker"]].iloc[:-3])  # три последних ключа вне строгого окна
    try:
        ok(len(m17_extra.strict(_L(), -1)) == len(_L()) - 3, "строгий dev: строки вне ключей пар dev-панели отброшены")
    finally:
        del m17_extra._KEYS[-1]
    X, Y, Z = _L(), _L(skip=((5, 1),)), _L(skip=((9, 2),))
    W, sub, idx, com = m17_seven._common({"X": X, "Y": Y, "Z": Z}, (2022,))
    keep = [(k, j) for j in range(6) for k in range(17) if (k, j) not in ((5, 1), (9, 2))]
    ok(len(W) == len(keep) and all(close(W[n].sum(), sum(float(_v(k, j)) for k, j in keep)) for n in "XYZ"), f"общий набор: {len(W)} ключей = пересечение трёх рядов")
    ok(m17_seven._dropped(idx["Y"], com) == "T09 2022: 1" and m17_seven._dropped(idx["Z"], com) == "T05 2022: 1" and m17_seven._dropped(idx["X"], com) == "T05 2022: 1; T09 2022: 1",
       "у каждой модели выпавшие ключи названы: бумага, год, число")
    bad = X.copy()
    bad.loc[0, "rv"] = 2.0
    try:
        m17_seven._common({"X": X, "B": bad}, (2022,))
        ok(False, "общий набор: другой факт RV на тех же ключах — отказ")
    except evalq.KeyMismatch:
        ok(True, "общий набор: другой факт RV на тех же ключах — отказ")
