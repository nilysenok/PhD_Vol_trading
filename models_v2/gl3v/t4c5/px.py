"""Р5-T4C5: бары M10 для Г0 и K1 — только ≤ 2025-12-31 (толкование (41)); dev — только < 2022-01-01 на чтении. Только `begin`, `open`, `close`.

`closes(scope)` — закрытие основной сессии (последний бар 10:00…18:40) по (бумага, дата): P_d для K1.
`bars_all(t, scope)` — все бары бумаги (ночной разрыв входит в Σr² по подряд идущим барам, как RV диссертации).
`rv_variants(b)` — Σr² с первой доходностью от закрытия предыдущего бара («с разрывом») и с первой доходностью ln(close/open) бара («без разрыва»), по дате первого бара.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2 import daily as DL
from models_v2.gl3v.t4 import c1_m10 as M

CUT = {"dev": pd.Timestamp("2022-01-01"), "full": M.CUT}


def bars_all(t: str, scope: str = "dev") -> pd.DataFrame:
    if scope not in CUT:
        raise ValueError(f"scope {scope!r}: dev или full")
    b = pd.read_parquet(M.BARS / f"{t}.parquet", filters=[("begin", "<", CUT[scope])], columns=["begin", "open", "close"])
    if len(b) and b["begin"].max() >= CUT[scope]:
        raise RuntimeError(f"{t}: бары за границей чтения")
    return b.sort_values("begin").reset_index(drop=True)


def closes(scope: str = "dev", tickers: list | None = None) -> pd.DataFrame:
    out = []
    for t in tickers or M_TICKERS():
        main = DL.main_session(bars_all(t, scope))
        c = main.groupby(main["begin"].dt.normalize())["close"].last()
        out.append(pd.DataFrame({"ticker": t, "date": c.index, "close": c.to_numpy(float)}))
    return pd.concat(out, ignore_index=True)


def M_TICKERS() -> list:
    return sorted(p.stem for p in M.BARS.glob("*.parquet") if p.stem != "IMOEX")


def rv_variants(b: pd.DataFrame) -> pd.DataFrame:
    """Строки — даты; столбцы `with_gap`, `no_gap` (Σr²)."""
    lc, op = np.log(b["close"].to_numpy(float)), np.log(b["open"].to_numpy(float))
    day = b["begin"].dt.normalize()
    r = np.diff(lc, prepend=np.nan)
    first = (day != day.shift(1)).to_numpy()
    r_with = np.where(first & np.isnan(r), lc - op, r)
    r_no = np.where(first, lc - op, r)
    return pd.DataFrame({"with_gap": pd.Series(r_with ** 2).groupby(day).sum(), "no_gap": pd.Series(r_no ** 2).groupby(day).sum()})
