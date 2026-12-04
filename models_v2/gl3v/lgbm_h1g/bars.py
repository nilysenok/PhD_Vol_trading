"""Бары M10 с предикатом даты ПРИ чтении parquet (замечание З4 проверки H1A) и таблица признаков диапазона (lx, lx5) на окне scope.

`lgbm_h1a.rng.load_bars` читает `read_parquet(filters=...)` и допускает только dev-границу; проверка `check_bars` стоит после чтения. Файлы баров проекта
состоят из ОДНОЙ группы строк (проверено по метаданным), поэтому отбор групп по статистике ничего не даёт. Здесь файл читается потоком пакетов по `BATCH`
строк (`ParquetFile.iter_batches`): пакет, в котором встретился бар с begin ≥ границы, обрезается, чтение останавливается — дальнейшие пакеты не
декодируются. В память кадра строки ≥ границы не попадают никогда; в декодере на мгновение может оказаться только один пакет (≤ BATCH строк) на границе.
Досрочная остановка верна для файла, отсортированного по begin: порядок проверяется на прочитанном (нарушение — отказ), а на dev-части для всех 17 бумаг
таблица признаков равна сохранённой таблице листа H1A побитно (`equal_to_h1a`, `--bars-equal`); старый загрузчик на реальных файлах не вызывается.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import guard, rng
from models_v2.gl3v.lgbm_h1g import spec

COLS = ["begin", "open", "high", "low", "close"]


class BarsError(RuntimeError):
    """Бары нельзя читать так: граница позже отложенной выборки или файл не отсортирован."""


def load_bars(root, t: str, cut: pd.Timestamp, batch: int | None = None, journal: list | None = None) -> pd.DataFrame:
    """Бары бумаги `t` строго до `cut` (begin < cut), по возрастанию begin. `journal` — дополняется (бумага, граница, прочитано пакетов)."""
    cut = pd.Timestamp(cut)
    if cut > spec.FWD_FROM:
        raise BarsError(f"граница баров {cut.date()} позже {spec.FWD_FROM.date()}: отложенная выборка не читается")
    p = guard.guard_path(Path(root) / rng.BARS_DIR / f"{t}.parquet")
    parts, last, n_batches = [], None, 0
    for b in pq.ParquetFile(p).iter_batches(batch_size=batch or spec.BATCH, columns=COLS):
        n_batches += 1
        x = b.to_pandas()
        if not x["begin"].is_monotonic_increasing or (last is not None and x["begin"].iloc[0] < last):
            raise BarsError(f"{t}: бары не отсортированы по begin — досрочная остановка чтения небезопасна")
        last = x["begin"].iloc[-1]
        ok = x["begin"] < cut
        if ok.any():
            parts.append(x[ok])
        if not ok.all():
            break  # дальше файла не читаем
    if journal is not None:
        journal.append((t, str(cut.date()), n_batches))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)
    if len(out) == 0 or out["begin"].max() >= cut:
        raise BarsError(f"{t}: бары пусты или ≥ {cut.date()}")
    return out.sort_values("begin").reset_index(drop=True)


def bars_table(ext: Path, scope: str, journal: list | None = None) -> pd.DataFrame:
    """(date, ticker, lx, lx5) 17 бумаг на окне scope: dev — begin < 2021-12-31; full — begin < 2026-03-02. Функции признаков — `lgbm_h1a.rng` без правки."""
    cut = spec.BAR_CUT[scope]
    parts = [rng.lx_feats(load_bars(ext, t, cut, journal=journal), k).assign(ticker=t) for k, t in enumerate(data.TICKERS)]
    return pd.concat(parts, ignore_index=True)


def equal_to_h1a(ext: Path, features: Path, journal: list | None = None) -> dict:
    """Известный ответ на реальных dev-файлах: `bars_table(dev)` = lx, lx5 в сохранённой таблице листа H1A (`FEATURES.parquet`), побитно, по строкам этой
    таблицы. Старый загрузчик `rng.load_bars` на реальных файлах не вызывается (он декодирует файл целиком). {бумага: равно}; ключ "rows" — число строк."""
    mine = bars_table(ext, "dev", journal)
    old = pd.read_parquet(features, columns=["date", "ticker", "lx", "lx5"])
    m = old.merge(mine, on=["date", "ticker"], how="left", suffixes=("_old", ""), validate="one_to_one")
    got = {t: all(np.array_equal(g[f"{c}_old"].to_numpy(float), g[c].to_numpy(float), equal_nan=True) for c in ("lx", "lx5"))
           for t, g in m.groupby("ticker")}
    got["rows"] = int(len(m))
    return got
