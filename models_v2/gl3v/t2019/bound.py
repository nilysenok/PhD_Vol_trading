"""Граница шага 2019: обучение и блок ранней остановки не видят 2019; оценка — только 2019. Повторный расчёт HAR-J FINAL на шаге 2019."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import data, wf
from . import spec


class BoundaryError(Exception):
    """Шаг 2019 нарушает границу теста 2019."""


def check_step(pr: pd.DataFrame, st: wf.Step, year: int = spec.YEAR, train_end: pd.Timestamp = spec.TRAIN_END) -> dict:
    """Проверка шага `st` над парами `pr`: обучение — t⁺ ≤ train_end; блок ранней остановки — даты ≤ train_end; тест — только строки года.
    Возвращает факты: размеры, число строк блока ранней остановки с t⁺ в 2019 (историческая процедура `diss` — не очищена по t⁺)."""
    if len(st.train) == 0 or len(st.test) == 0:
        raise BoundaryError("пустое обучение или тест")
    if pr["tp"][st.train].max() > train_end:
        raise BoundaryError(f"в обучении пара с t⁺ {pr['tp'][st.train].max().date()} > {train_end.date()}")
    if st.val is not None and len(st.val) and pr["date"][st.val].max() > train_end:
        raise BoundaryError(f"в блоке ранней остановки дата {pr['date'][st.val].max().date()} > {train_end.date()}")
    if not (pr["date"][st.test].dt.year == year).all():
        raise BoundaryError(f"оценка не на {year}")
    nv = 0 if st.val is None else int((pr["tp"][st.val] > train_end).sum())
    return {"n_train": int(len(st.train)), "n_val": 0 if st.val is None else int(len(st.val)), "n_test": int(len(st.test)),
            "train_tp_max": pr["tp"][st.train].max().date().isoformat(), "val_tp_in_2019": nv}


def pairs_h(h: int) -> pd.DataFrame:
    return data.pairs(data.load("dev", "diss", fill="median"), h)


def boundary_table(hs=spec.HS) -> list:
    """Факты границы шага 2019 по реальным парам: h × режим (`diss` — историческая, `purged` — с очисткой по t⁺)."""
    rows = []
    for h in hs:
        pr = pairs_h(h)
        for mode in wf.MODES:
            rows.append({"h": h, "mode": mode} | check_step(pr, wf.split(pr, spec.YEAR, 0, mode)))
    return rows


def rerun_harj(h: int) -> dict:
    """Заново считает шаг 2019 HAR-J FINAL движком T1 (scope dev) и сверяет ln ŷ с записанным рядом `T1-FULL-FINAL_h<h>`."""
    from ..t1 import engine, full  # noqa: PLC0415 — тяжёлый импорт только для повтора

    new = engine.base_forecast(full.final_cfg(), h, "dev")
    old = pd.read_parquet(engine.OUT / f"T1-FULL-FINAL_h{h}.parquet")
    a, b = (d[d["step"] == spec.YEAR][["date", "ticker", "lnf"]] for d in (new, old))
    m = a.merge(b, on=["date", "ticker"], suffixes=("_new", "_old"), validate="one_to_one")
    if len(m) != len(a) or len(m) != len(b) or len(m) == 0:
        raise BoundaryError(f"h={h}: ключи шага 2019 не совпали ({len(a)}/{len(b)}/{len(m)})")
    diff = float(np.max(np.abs(m["lnf_new"] - m["lnf_old"])))
    return {"h": h, "n": int(len(m)), "max_abs_diff": diff, "bitwise": bool(np.array_equal(m["lnf_new"], m["lnf_old"]))}
