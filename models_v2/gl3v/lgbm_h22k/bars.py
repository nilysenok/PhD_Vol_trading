"""P_d слоя K1: закрытие основной сессии дня d из баров M10 data-root. Предикат `begin < границы окна` — при чтении (pyarrow), строка за границей в память не попадает.

Основная сессия — `models_v2.daily.main_session` (бары 10:00…18:40), закрытие — последний бар дня (как `t4c5.px.closes`; здесь только путь читается из data-root, а не из копии).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from models_v2 import daily as DL
from models_v2.gl3v.lgbm_h22a.load import TICKERS
from models_v2.gl3v.lgbm_h22k import window as W


def limit(win) -> pd.Timestamp:
    return W.DEV_END if win.name == "dev" else W.FORBIDDEN_FROM


def closes(root, win, tickers=TICKERS, log: list | None = None) -> pd.DataFrame:
    """ticker, date, close (закрытие основной сессии); бары с begin ≥ границы окна не читаются."""
    lim, out = limit(win), []
    for t in tickers:
        p = Path(root) / W.BARS_REL.format(t)
        if not p.exists():
            raise SystemExit(f"нет входа {W.BARS_REL.format(t)} в {root}")
        b = ds.dataset(p).to_table(columns=["begin", "close"], filter=ds.field("begin") < lim.to_pydatetime()).to_pandas()
        if len(b) and b["begin"].max() >= lim:
            raise SystemExit(f"отказ: {t}: бар за границей чтения")
        main = DL.main_session(b.sort_values("begin"))
        c = main.groupby(main["begin"].dt.normalize())["close"].last()
        out.append(pd.DataFrame({"ticker": t, "date": c.index, "close": c.to_numpy(float)}))
        if log is not None:
            log.append({"file": W.BARS_REL.format(t), "строк": len(b), "последний_бар": str(b["begin"].max())})
    return pd.concat(out, ignore_index=True)
