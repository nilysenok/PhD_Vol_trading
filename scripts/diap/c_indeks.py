"""Ц13б: внутридневной индекс — чтение IMOEX 10 минут и столбец бара `ind_izm` (ДОП4 раздел 2, `C_KONTRAKT_DOP4.md`).

`ind_izm` бара бумаги с началом s в день D — доля `I1 / I0 − 1`: `I0` — закрытие последнего дня индекса строго раньше D (ряд `imoex_dni`),
`I1` — закрытие последнего бара индекса дня D, закрытого до бара сигнала (`begin + 10 мин ≤ s`). Бара нет — 0,0; нет `I0` — NaN.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dannye as D  # noqa: E402

SHAG_BARA = np.timedelta64(10, "m")  # бар индекса закрыт в момент `begin` + 10 минут; столбец `end` не читается


def chitat(put, konec):
    """Series `close` (float64) по `begin` (datetime64): рабочие дни, часы начала 10…18. Фильтр даты — в чтении parquet; `konec` позже
    03.02.2026 — `Otkaz`, позже 30.12.2021 — только внутри ворот (как `chitat_imoex`). Повтор `begin` — `Otkaz`."""
    gr = D._granica(D._granica_chteniya(konec, D._nastoyashchie({"imoex": put}, ["imoex"])))
    tip = pq.ParquetFile(put).schema_arrow.field("begin").type
    flt = [("begin", "<", gr.strftime("%Y-%m-%d") if pa.types.is_string(tip) else gr)]
    x = pq.read_table(put, columns=["begin", "close"], filters=flt).to_pandas()
    x["vremya"] = pd.to_datetime(x["begin"])
    x = D._chasy(x).sort_values("vremya", kind="mergesort")
    if x["vremya"].duplicated().any():
        raise D.Otkaz("индекс: повтор begin в %s" % put)
    s = pd.Series(x["close"].to_numpy("float64"), index=pd.DatetimeIndex(x["vremya"]), name="close")
    s.index.name = "begin"
    return s


def _vzyat(znacheniya, pos):
    """`znacheniya[pos]`, где `pos` ≥ 0; иначе NaN (пустой ряд — всё NaN)."""
    out = np.full(len(pos), np.nan)
    m = pos >= 0
    out[m] = znacheniya[pos[m]]
    return out


def stolbec(vremya, den, indeks, imoex_dni):
    """Столбец `ind_izm` (float64, доля) по барам бумаги: `vremya` — начала баров, `den` — их дни, `indeks` — `chitat` (по возрастанию
    `begin`), `imoex_dni` — закрытия IMOEX по дням (тот же ряд, что у `tr_rynok_*`). Нет `I0` — NaN; нет закрытого бара индекса того же
    дня — 0,0 (о сегодняшнем дне сведений нет)."""
    s = np.asarray(vremya, dtype="datetime64[ns]")
    d = np.asarray(den, dtype="datetime64[ns]")
    ib = indeks.index.to_numpy("datetime64[ns]")
    iv = indeks.to_numpy("float64")
    dd = imoex_dni.index.to_numpy("datetime64[ns]")
    i0 = _vzyat(imoex_dni.to_numpy("float64"), np.searchsorted(dd, d, side="left") - 1)  # последний день индекса строго раньше D
    j = np.searchsorted(ib, s - SHAG_BARA, side="right") - 1  # последний бар индекса, закрытый не позже начала бара сигнала
    tot_den = _vzyat(ib.astype("datetime64[D]").astype("int64"), j) == d.astype("datetime64[D]").astype("int64")
    i1 = _vzyat(iv, j)
    with np.errstate(divide="ignore", invalid="ignore"):
        izm = np.where(tot_den, i1 / i0 - 1.0, 0.0)
    return np.where(np.isfinite(i0) & (i0 > 0), izm, np.nan).astype("float64")
