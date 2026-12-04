"""Таблица признаков кандидата по ключу (date, ticker): объём из панели (`lgbm_h1a.vol`), диапазон — только при `bars=True` и только dev.

Объём (vol20, vol60) считается из столбца `volume` панели `data.load(scope, "diss")` без бар; окна — по строкам панели бумаги (DOPOLNENIE.md).
Диапазон (lx, lx5) — `lgbm_h1a.rng` по барам M10: для кандидата H1-5.VOL функция чтения баров не вызывается ни в одном режиме;
для H1-5.OBA на full бары не готовятся (отказ до чтения), на dev — `rng.load_bars` с границей баров листа H1A.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import guard, rng, vol
from models_v2.gl3v.lgbm_h1f.spec import Cand


class BarsNotPrepared(RuntimeError):
    """Бары M10 для режима full не готовятся (кандидат с диапазоном ждёт решения владельца, вопрос Т4)."""


def bars_table(ext: Path, scope: str) -> pd.DataFrame:
    """(date, ticker, lx, lx5) 17 бумаг; только dev (шаг листа H1A)."""
    if scope != "dev":
        raise BarsNotPrepared("бары M10 в режиме full не готовятся в этом листе")
    parts = []
    for k, t in enumerate(data.TICKERS):
        parts.append(rng.lx_feats(rng.load_bars(Path(ext), t), k).assign(ticker=t))
    return pd.concat(parts, ignore_index=True)


def build(c: Cand, panel: pd.DataFrame, ext: Path, scope: str) -> pd.DataFrame:
    """(date, ticker) + признаки кандидата; панель — `data.load(scope, 'diss')` (даты ≤ границы scope)."""
    F = vol.volume_feats(panel)
    if c.bars:
        F = F.merge(bars_table(ext, scope), on=["date", "ticker"], how="left", validate="one_to_one")
    F = F[["date", "ticker"] + list(c.names)].sort_values(["ticker", "date"]).reset_index(drop=True)
    if scope == "dev":
        guard.check_dates(F)
    if F.duplicated(["date", "ticker"]).any():
        raise ValueError("дубли ключей в таблице признаков")
    return F
