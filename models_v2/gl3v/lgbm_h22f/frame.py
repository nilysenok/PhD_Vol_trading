"""Загрузка окна (dev или full): панель RV и ряд F3, кадр с якорями и закрытыми парами. Только чтение из data-root.

Фильтр дат — предикатом при чтении (pyarrow dataset), строки с датой ≥ FORBIDDEN_FROM в память не попадают. Файл целиком не хэшируется
(это было бы чтение): в журнал входов идут размер файла и sha256 уже отфильтрованной таблицы.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from models_v2.gl3v.lgbm_h22a import anchors, load
from models_v2.gl3v.lgbm_h22f import window as W

BAN = ("fwd", "OTL", "PROTOKOL_OTLOZH")  # отложенная выборка; «full» разрешён только как путь ряда окна full (проверка в `src`)


def src(root, rel: str, win: W.Window) -> Path:
    """Путь входа внутри data-root. Запрещённые имена и «full» вне пути ряда своего окна — отказ; нет файла — отказ."""
    if any(b in rel for b in BAN) or ("full" in rel and not (win.name == "full" and rel == win.series_rel)):
        raise SystemExit(f"отказ: запрещённый вход {rel}")
    p = Path(root) / rel
    if not p.exists():
        raise SystemExit(f"нет входа {rel} в {root}")
    return p


def _expr(win: W.Window):
    """Предикат чтения: dev — дата ≤ 31.12.2021; full — дата строго раньше FORBIDDEN_FROM (читается в момент вызова)."""
    col = ds.field("date")
    if win.name == "dev":
        return col <= pa.scalar(W.CUT_DEV.to_pydatetime(), pa.timestamp("ns"))
    return col < pa.scalar(W.FORBIDDEN_FROM.to_pydatetime(), pa.timestamp("ns"))


def read_filtered(root, rel: str, win: W.Window, columns: list, log: list | None = None) -> pd.DataFrame:
    p = src(root, rel, win)
    t = ds.dataset(p).to_table(columns=columns, filter=_expr(win)).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if log is not None:
        h = hashlib.sha256(pd.util.hash_pandas_object(t, index=False).to_numpy().tobytes()).hexdigest()[:16]
        log.append({"file": rel, "размер": p.stat().st_size, "sha256_после_фильтра": h, "строк": len(t)})
    return t


def read_panel(root, win: W.Window, log: list | None = None) -> pd.DataFrame:
    """RV 17 бумаг (date, ticker, rv) окна; не все 17 бумаг — отказ."""
    t = read_filtered(root, load.PANEL, win, ["date", "ticker", "rv"], log)
    P = t[t["ticker"].isin(load.TICKERS)]
    if set(P["ticker"]) != set(load.TICKERS):
        raise SystemExit("отказ: в панели не все 17 бумаг")
    return P


def read_f3(root, win: W.Window, log: list | None = None) -> pd.DataFrame:
    """Ряд F3 окна (date, ticker, rv, f) после предиката чтения; для full — годы даты 2017–2025."""
    F = read_filtered(root, win.series_rel, win, ["date", "ticker", "rv", "f"], log)
    F = F[F["date"] <= win.row_last]
    if win.row_first is not None:
        F = F[F["date"] >= win.row_first]
    return F.reset_index(drop=True)


def guard(D: pd.DataFrame, win: W.Window, what: str) -> None:
    """Отказ, если дата позже границы окна или у строки нет t⁺ либо t⁺ не раньше границы."""
    if pd.to_datetime(D["date"]).max() > win.row_last:
        raise SystemExit(f"отказ: {what}: дата позже {win.row_last.date()}")
    lim = win.tp_lt if win.tp_lt is not None else W.FORBIDDEN_FROM
    if "tp" in D.columns and (D["tp"].isna().any() or pd.to_datetime(D["tp"]).max() >= lim):
        raise SystemExit(f"отказ: {what}: строка без t⁺ или с t⁺ ≥ {lim.date()}")


def build(root, win: W.Window, log: list | None = None, P: pd.DataFrame | None = None, F: pd.DataFrame | None = None) -> pd.DataFrame:
    """Кадр окна: date, ticker, rv, f3, am, ag, tp, y, yr. Якоря — по сессиям СВОЕЙ бумаги строго по день d; t⁺ — по сессиям своей бумаги."""
    P = read_panel(root, win, log) if P is None else P
    F = read_f3(root, win, log) if F is None else F
    guard(F, win, "ряд F3")
    A = anchors.pairs_of(anchors.roll_anchors(P))
    D = F.rename(columns={"f": "f3"}).merge(A.drop(columns="rv"), on=["date", "ticker"], how="left", validate="one_to_one")
    guard(D, win, "кадр")
    if not np.allclose(D["rv"], D["y"], rtol=1e-12):
        raise SystemExit("отказ: факт ряда ≠ RV панели дня t⁺")
    D = D[D["rv"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    D["yr"] = D["date"].dt.year
    return D
