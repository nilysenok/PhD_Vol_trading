"""Чтение файла опоры и охрана: предикат даты при чтении, ключи, согласованность строки, PIT. Опора не пересчитывается — только читается (`data/regen/gl3v_lgbm/nh/opora`).

Присоединение к парам панели — по ключу (ticker, date); сверка `tp` и `rv` (= цель пары). Строка опоры без `f` (нет якоря / мало пар / окна) — NaN: для вида `P` строка остаётся,
для вида `O` вне обучения. PIT-охрана независима от выбора строк: `t_max < date` и `tp_max < date` на КАЖДОЙ использованной строке (оценка не видела цель строки).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nh5 import spec

COLS = ["ticker", "date", "tp", "rv", "f", "z", "zraw", "repl", "v_den", "v_nedelya", "v_mesyac", "v_skachok", "v_const", "rannij", "anchor", "t_max", "tp_max"]
PARTS = ("v_den", "v_nedelya", "v_mesyac", "v_skachok", "v_const")


class OporaError(RuntimeError):
    """Опора нарушает охрану: ключи, согласованность, PIT или дата позже предела."""


def read(path: Path, bound: pd.Timestamp, log: list | None = None, tp_bound: pd.Timestamp | None = None) -> pd.DataFrame:
    """Строки с датой прогноза ≤ bound и датой цели ≤ tp_bound (по умолчанию bound), предикат при чтении; позже предела блока — отказ."""
    tpb = bound if tp_bound is None else tp_bound
    if max(bound, tpb) > spec.LIMIT:
        raise OporaError(f"граница чтения {max(bound, tpb).date()} позже {spec.LIMIT.date()}")
    d = pd.read_parquet(path, columns=COLS, filters=[("date", "<=", bound), ("tp", "<=", tpb)])
    for c, b in (("date", bound), ("tp", tpb)):
        if len(d) and pd.to_datetime(d[c]).max() > b:
            raise OporaError(f"{path.name}: {c} {pd.to_datetime(d[c]).max().date()} позже {b.date()}")
    if log is not None:
        log.append({"file": str(path), "bound": str(bound.date()), "tp_bound": str(tpb.date()), "rows": int(len(d))})
    return d


def check_identity(op: pd.DataFrame) -> None:
    """На строках с `f`: zraw = сумма частей; f = clip(z, 0)^(1/λ) с полом 1e-10. Сдвиг столбца относительно строки ломает равенство."""
    d = op[op["f"].notna()]
    s = d[list(PARTS)].sum(axis=1).to_numpy(float)
    if not np.allclose(s, d["zraw"].to_numpy(float), rtol=1e-9, atol=1e-12):
        raise OporaError("части опоры не складываются в zraw: столбцы сдвинуты или подменены")
    f = np.clip(np.power(np.clip(d["z"].to_numpy(float), 0.0, None), 1.0 / spec.LAM), spec.EPS, None)
    if not np.allclose(f, d["f"].to_numpy(float), rtol=1e-9, atol=0):
        raise OporaError("f не равен z^(1/λ): прогноз опоры сдвинут или подменён")


def check_day_coef(m: pd.DataFrame, tol: float = 1e-9) -> None:
    """Независимая от кода опоры проверка сдвига: вклад дня = коэффициент × RV_t^λ, а коэффициент один на (бумага, якорь). Строка, взятая со сдвигом, ломает постоянство отношения."""
    d = m[m["f"].notna() & (m["rv_t"] > 0)]
    b = d["v_den"].to_numpy(float) / np.power(d["rv_t"].to_numpy(float), spec.LAM)
    g = pd.Series(b, index=d.index).groupby([d["ticker"], d["anchor"]])
    spread = (g.max() - g.min()) / (g.mean().abs() + 1e-300)
    if (spread > tol).any():
        raise OporaError(f"вклад дня не пропорционален RV_t^λ внутри якоря ({int((spread > tol).sum())} групп): опора взята со сдвигом")


def check_pit(op: pd.DataFrame) -> None:
    """Оценка строки видела только данные раньше даты прогноза: t_max < date и tp_max < date (включая обучающие строки)."""
    d = op[op["f"].notna()]
    bad_t = (pd.to_datetime(d["t_max"]) >= pd.to_datetime(d["date"])) | d["t_max"].isna()
    bad_tp = (pd.to_datetime(d["tp_max"]) >= pd.to_datetime(d["date"])) | d["tp_max"].isna()
    if bad_t.any() or bad_tp.any():
        raise OporaError(f"PIT: строк с t_max ≥ даты {int(bad_t.sum())}, с tp_max ≥ даты {int(bad_tp.sum())}: опора видела цель строки")


def attach(pr: pd.DataFrame, op: pd.DataFrame) -> pd.DataFrame:
    """Опора в порядке строк пар `pr` (NaN там, где строки опоры нет); ключи, `tp`, `rv` обязаны совпасть; охрана identity и PIT."""
    check_identity(op)
    check_pit(op)
    k = pr[["ticker", "date", "tp", "y"]].assign(rv_t=pr["rv"].to_numpy()).reset_index(drop=True)
    m = k.merge(op, on=["ticker", "date"], how="left", suffixes=("", "_op"), validate="one_to_one")
    have = m["rv"].notna()
    if not (m.loc[have, "tp"].to_numpy() == m.loc[have, "tp_op"].to_numpy()).all():
        raise OporaError("дата цели опоры не равна t⁺ пары: опора сдвинута")
    if not np.allclose(m.loc[have, "y"].to_numpy(float), m.loc[have, "rv"].to_numpy(float), rtol=1e-9, atol=0):
        raise OporaError("rv опоры не равен цели пары: опора сдвинута")
    if len(op) and not set(zip(op["ticker"], op["date"])) <= set(zip(k["ticker"], k["date"])):
        raise OporaError("в файле опоры есть строки, которых нет среди пар панели")
    check_day_coef(m)
    return m.drop(columns=["tp_op"])


def has_opora(m: pd.DataFrame) -> np.ndarray:
    return m["f"].notna().to_numpy()


def p_matrix(m: pd.DataFrame) -> np.ndarray:
    """Семь столбцов вида P: ln f, вклады день / неделя / месяц / скачок, repl, rannij; NaN там, где опоры нет."""
    ok = has_opora(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        cols = [np.log(m["f"].to_numpy(float))] + [m[c].to_numpy(float) for c in ("v_den", "v_nedelya", "v_mesyac", "v_skachok")]
    cols += [np.where(ok, m["repl"].astype(float).to_numpy(), np.nan), np.where(ok, m["rannij"].astype(float).to_numpy(), np.nan)]
    return np.column_stack(cols)


def ln_f(m: pd.DataFrame) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(m["f"].to_numpy(float))
