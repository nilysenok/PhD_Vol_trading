"""H22-80 / H22-81 / H22-82 (В21-CLOCK): определения признаков и состав ступеней — записаны до счёта (REGISTR.md), после просмотра не меняются.

Индекс времени `ti_session` — номер торговой сессии даты d от начала панели dev: позиция d среди отсортированных различных дат панели (0 у первой даты, 2014-06-09). Известен на d: зависит
только от числа сессий до d включительно; детерминирован. Контроль C80 — тот же столбец, значения перемешаны по датам (перестановка `default_rng(SHUF_SEED)`).

Рыночный блок (9 столбцов, окна — по строкам собственного ряда назад от d, включая d; сдвиг ряда 0 для всех, `docs/plany/lgbm/vneshnie/ISTOCHNIKI_2026-12-05.md`):
  mk_lnrvi = ln RVI(d), mk_d5_lnrvi = ln RVI(d) − ln RVI(5 строк назад), mk_d22_lnrvi — то же за 22;
  mk_rvp1 / mk_rvp5 / mk_rvp22 = ln( √(среднее за 1 / 5 / 22 строки IMOEX от ln²(High/Low)/(4 ln 2)) + 1e-10 ) — оценка Паркинсона;
  mk_ret22 = ln IMOEX(d) − ln IMOEX(22 строки назад); mk_kr = ключевая ставка, действующая на d (последняя строка таблицы ЦБ ≤ d), %; mk_dkr66 = mk_kr − ставка 66 строк таблицы назад.
Окно без полного числа значений — пропуск; пропуски — медиана обучающей части ≤ 2017-12-31 (`data._median_fill`, как у всей матрицы). Контроль C81 — тот же блок, взятый с сессии d − 252 панели.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STAGES = ("H22-80", "H22-81", "H22-82")
CONTROLS = ("C80", "C81")
ALL = STAGES + CONTROLS
BS_STAGE, BS_CONTROL = tuple(range(0, 9)), (0,)  # b = 0 — полный набор строк, b = 1…8 — возмущения схемы H22-60; у контролей — только полный набор
TI = "ti_session"
SHUF_SEED, LAG = 7, 252
BLOCK = ("mk_lnrvi", "mk_d5_lnrvi", "mk_d22_lnrvi", "mk_rvp1", "mk_rvp5", "mk_rvp22", "mk_ret22", "mk_kr", "mk_dkr66")
LN2x4 = 4.0 * np.log(2.0)
EPS = 1e-10


def bs_of(stage: str) -> tuple:
    return BS_CONTROL if stage in CONTROLS else BS_STAGE


def time_index(dates: pd.DatetimeIndex) -> pd.Series:
    """Номер сессии: 0, 1, 2, … по отсортированным различным датам; значение на d зависит только от дат ≤ d."""
    u = pd.DatetimeIndex(np.unique(np.asarray(dates, "datetime64[ns]")))
    return pd.Series(np.arange(len(u), dtype=float), index=u)


def shuffled(ti: pd.Series, seed: int = SHUF_SEED) -> pd.Series:
    """Контроль C80: те же значения, перемешаны по датам (привязка ко времени разрушена, распределение сохранено)."""
    return pd.Series(np.random.default_rng(seed).permutation(ti.to_numpy()), index=ti.index)


def roll(x: pd.Series, k: int, fn: str = "mean") -> pd.Series:
    """Строгое окно назад из k строк ряда (включая текущую); нет всех k значений — пропуск."""
    return getattr(x.rolling(k, min_periods=k), fn)()


def block(rvi: pd.Series, imoex: pd.DataFrame, kr: pd.Series, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Рыночный блок на сессиях cal. rvi — close RVI; imoex — столбцы close, high, low; kr — ставка по строкам таблицы ЦБ. Все ряды — по возрастанию даты; значение на d — по данным ≤ d."""
    lr = np.log(rvi.where(rvi > 0))
    v = np.log(imoex["high"] / imoex["low"]) ** 2 / LN2x4
    li = np.log(imoex["close"].where(imoex["close"] > 0))
    own = pd.DataFrame({"mk_lnrvi": lr, "mk_d5_lnrvi": lr - lr.shift(5), "mk_d22_lnrvi": lr - lr.shift(22)})
    px = pd.DataFrame({f"mk_rvp{k}": np.log(np.sqrt(roll(v, k)) + EPS) for k in (1, 5, 22)} | {"mk_ret22": li - li.shift(22)})
    out = pd.concat([own.reindex(cal), px.reindex(cal)], axis=1)
    kk = kr.dropna()
    out["mk_kr"] = kk.reindex(kk.index.union(cal)).ffill().reindex(cal).to_numpy()  # ставка, действующая на d: последняя строка таблицы ≤ d (уровень в силе, не заполнение пропуска)
    out["mk_dkr66"] = (kk - kk.shift(66)).reindex(kk.index.union(cal)).ffill().reindex(cal).to_numpy()
    return out[list(BLOCK)]


def lagged(F: pd.DataFrame, n: int = LAG) -> pd.DataFrame:
    """Контроль C81: значение на сессии i — значение сессии i − n (старые данные, без заглядывания; первые n сессий — пропуск)."""
    return F.shift(n)
