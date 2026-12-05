"""Цели окна и закрытие обучающих строк (PIT) листа В20-H5L: чистые функции над таблицами, файлов не читают.

Цель окна (H5-62): ỹ_t = среднее ln(RV_{t+j} + EPS), j = lo…hi, по строкам панели ТОЙ ЖЕ бумаги (`shift(-j)`, как в `common.data._add_targets`); пропуск в окне — цель пусто.
Закрытие: строка входит в обучение якоря A, только если ВСЁ окно цели закрыто — дата дня t+hi не позже границы обучения edge = 31.12.(A−1−k); k = 2, у якоря с коротким обучением k = 1
(определяется по блоку ES `eng.make_split`). TR (H5-64): обучение года Y — пары t⁺ ≤ 31.12.(Y−1−skip) (`wf.split(mode="purged")`).
Функции `closure_problems` / `tr_problems` — утверждения, которыми обучение проверяет себя; мутант «закрытие по t+5» и «по дате t» ловится в тестах.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import wf
from models_v2.gl3v.t3 import core

EPS = core.EPS


def window_columns(P: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    """date, ticker, yw (среднее ln(RV + EPS) дней t+lo…t+hi), tpw (дата дня t+hi); P — панель date, ticker, rv. Порядок строк P сохраняется."""
    ln = pd.Series(np.log(P["rv"].to_numpy(float) + EPS), index=P.index)
    g = ln.groupby(P["ticker"].to_numpy())
    yw = pd.concat([g.shift(-j) for j in range(lo, hi + 1)], axis=1).mean(axis=1, skipna=False)
    tpw = P.groupby("ticker")["date"].shift(-hi)
    return pd.DataFrame({"date": P["date"].to_numpy(), "ticker": P["ticker"].to_numpy(), "yw": yw.to_numpy(), "tpw": tpw.to_numpy()})


def attach_window(pr: pd.DataFrame, P: pd.DataFrame, lo: int, hi: int) -> tuple:
    """(yw, tpw) для строк пар pr по ключу (date, ticker); порядок pr сохраняется, ключ единственный."""
    m = pr[["date", "ticker"]].merge(window_columns(P, lo, hi), on=["date", "ticker"], how="left", validate="one_to_one")
    if not ((m["date"].to_numpy() == pr["date"].to_numpy()).all() and (m["ticker"].to_numpy() == pr["ticker"].to_numpy()).all()):
        raise ValueError("подключение цели окна изменило порядок или число строк")
    return m["yw"].to_numpy(float), m["tpw"].to_numpy("datetime64[ns]")


def edge_of(pr: pd.DataFrame, es: np.ndarray, A: int) -> pd.Timestamp:
    """Граница обучения цепочки якоря A: 31.12.(A−1−k), k = A − первый год блока ES (2 у GF175; 1 у короткого обучения якоря 2017)."""
    k = A - int(pr.loc[es, "date"].dt.year.min())
    return pd.Timestamp(A - 1 - k, 12, 31)


def window_rows(fit: np.ndarray, yw: np.ndarray, tpw: np.ndarray, edge: pd.Timestamp) -> tuple:
    """(строки обучения с закрытым окном цели, сколько снято): остаются строки fit с конечной целью окна и датой конца окна ≤ edge."""
    ok = np.isfinite(yw[fit]) & (tpw[fit] <= np.datetime64(edge))
    return fit[ok], int((~ok).sum())


def closure_problems(rows: np.ndarray, tpw: np.ndarray, edge: pd.Timestamp) -> list:
    """Утверждение закрытия: у каждой обучающей строки окно цели заканчивается не позже edge (иначе — заглядывание за границу обучения)."""
    late = tpw[rows] > np.datetime64(edge)
    nat = np.isnat(tpw[rows])
    return ([f"{int(late.sum())} обучающих строк с концом окна цели после {edge.date()}"] if late.any() else []) + ([f"{int(nat.sum())} строк без конца окна"] if nat.any() else [])


def tr_rows(pr: pd.DataFrame, Y: int, skip: int) -> np.ndarray:
    """Строки обучения TR года Y: пары с t⁺ ≤ 31.12.(Y−1−skip) (закрытие по t⁺, не по дате t)."""
    return wf.split(pr, Y, skip_years=skip, mode="purged").train


def tr_problems(pr: pd.DataFrame, rows: np.ndarray, Y: int, skip: int) -> list:
    """Утверждения TR: ни одной пары с t⁺ позже границы; в обучении ВСЕ закрытые к границе пары."""
    edge = pd.Timestamp(Y - 1 - skip, 12, 31)
    bad = []
    if len(rows) == 0 or pr.loc[rows, "tp"].max() > edge:
        bad.append(f"TR {Y}: пара с t⁺ после {edge.date()} в обучении (или обучение пусто)")
    if len(rows) != int((pr["tp"] <= edge).sum()):
        bad.append(f"TR {Y}: в обучении не все закрытые пары (нужно {int((pr['tp'] <= edge).sum())}, есть {len(rows)})")
    return bad
