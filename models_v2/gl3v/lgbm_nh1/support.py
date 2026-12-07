"""Опора новой HAR-J на строках пар LightGBM: чтение файла с предикатом даты, выравнивание по (бумага, дата), проверки PIT и сдвига.

Опора строки берётся ТОЛЬКО из её строки файла (`lgbm_nh`): поля `t_max`, `tp_max` — последняя дата и последняя цель обучения её оценки, обе раньше даты прогноза.
Файл не пересчитывается. Чтение — функцией `lgbm_h1f.access.read_filtered` (строки позже границы в память не попадают).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1f import access
from models_v2.gl3v.lgbm_nh import pit
from models_v2.gl3v.lgbm_nh1 import spec


class SupportError(RuntimeError):
    """Опора строки заглядывает вперёд, не совпала со строкой пары или строка без опоры там, где она обязательна."""


def read(path: Path, until: pd.Timestamp) -> pd.DataFrame:
    """Строки файла опоры с датой < `until` (предикат при чтении); не позже предела блока."""
    if until > spec.LIMIT + pd.Timedelta(days=1):
        raise SupportError(f"граница чтения {until.date()} позже предела блока {spec.LIMIT.date()}")
    return access.read_filtered(Path(path), until, columns=spec.SUP_COLS)


def read_t19(general: Path, t19: Path, until: pd.Timestamp) -> pd.DataFrame:
    """Опора прогона теста 2019: строки с датой до 2017 — общий файл (честные якоря), с 2018 — файл `OPORA_T2019` (оценка по парам цели ≤ 31.12.2017)."""
    g, t = read(general, min(until, pd.Timestamp("2018-01-01"))), read(t19, until)
    return pd.concat([g[g["date"] < pd.Timestamp("2018-01-01")], t[t["date"] >= pd.Timestamp("2018-01-01")]], ignore_index=True)


def align(pr: pd.DataFrame, sup: pd.DataFrame) -> pd.DataFrame:
    """Опора на строках `pr` (тот же порядок и индекс): левое слияние по (бумага, дата); цель и дата цели строки опоры обязаны совпасть со строкой пары.

    Сдвиг опоры на строку (чужая строка файла) ловится здесь: у чужой строки другая цель `rv`.
    """
    s = sup.rename(columns={"tp": "tp_s", "rv": "rv_s"})
    m = pr[["ticker", "date"]].merge(s, on=["ticker", "date"], how="left", validate="one_to_one")
    m.index = pr.index
    got = m["tp_s"].notna().to_numpy()
    if (m.loc[got, "tp_s"].to_numpy() != pr.loc[got, "tp"].to_numpy()).any():
        raise SupportError("дата цели строки опоры не совпала с датой цели пары")
    if not np.allclose(m.loc[got, "rv_s"].to_numpy(float), pr.loc[got, "y"].to_numpy(float), rtol=1e-9, atol=0.0):
        raise SupportError("цель строки опоры не совпала с целью пары (сдвиг опоры или чужая панель)")
    return m


def check_pit(al: pd.DataFrame) -> None:
    """Заглядывания нет: у каждой строки с опорой `t_max` и `tp_max` раньше даты прогноза (границы — независимо от `lgbm_nh.pit`, литерально)."""
    d = al[al["f"].notna()]
    if (d["t_max"] >= d["date"]).any() or (d["tp_max"] >= d["date"]).any() or d["t_max"].isna().any() or d["tp_max"].isna().any():
        raise SupportError("опора: последняя дата или цель обучения оценки не раньше даты прогноза (оценка видела строку)")
    v = pit.violations(d)
    if any(v.values()):
        raise SupportError(f"lgbm_nh.pit: {v}")


def has(al: pd.DataFrame) -> np.ndarray:
    """Строка с опорой: `f` конечен и > 0."""
    f = al["f"].to_numpy(float)
    return np.isfinite(f) & (f > 0)


def extras(al: pd.DataFrame) -> np.ndarray:
    """7 столбцов вида P: `ln f`, четыре вклада (шкала формы), `repl`, `rannij`; NaN там, где опоры нет."""
    ok = has(al)
    out = np.full((len(al), len(spec.EXTRA)), np.nan)
    f = np.where(ok, al["f"].to_numpy(float), 1.0)
    cols = [np.log(f)] + [al[c].to_numpy(float) for c in spec.EXTRA[1:5]] + [al["repl"].astype(float).to_numpy(), al["rannij"].astype(float).to_numpy()]
    for j, c in enumerate(cols):
        out[ok, j] = c[ok]
    return out
