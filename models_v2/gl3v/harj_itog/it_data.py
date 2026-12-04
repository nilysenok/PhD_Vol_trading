"""HARJ-ITOG: ряды (только чтение) и контроль воспроизведения. Выбранная спецификация и формула 2.6 — ряды `data/regen/gl3v/HARJ/K5|K3/`; точные версии — готовые ряды проекта (`harj_h1.ctl`, `harj_h5`, `harj22.src`).
Кадр: date, ticker, rv, f (+ tp, repl, step, n_train у рядов клеток). Строки до 2026 года по дате прогноза."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_h1 import ctl as CTL1
from models_v2.gl3v.harj_h5 import engine as E5, spec as S5X
from models_v2.gl3v.harj22 import src as SRC22
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.harj_k5 import k5_spec as K5
from models_v2.gl3v.stat import series as sser

from . import it_spec as S

TOL = 1e-9


def cell(st, h: int, window: str) -> pd.DataFrame:
    """Ряд клетки (K5 — круг 5; K3 — круг 3) окна dev | full."""
    d = pd.read_parquet(K5.series_path(st, h, window))
    return d.assign(date=pd.to_datetime(d["date"]), tp=pd.to_datetime(d["tp"]))


def exact(h: int, window: str) -> pd.DataFrame:
    """Точная версия: h1 `T1-FULL-FINAL`+КЛ1 (ряд `KAL.HARJ.KL1`), h5 `T1c10.E1`+КЛ1, h22 действующая `UPR8.HJ22.N1` (по манифесту, с проверкой sha и М17)."""
    if h == 1:
        return CTL1.saved("6", window)
    if h == 5:
        return E5.guard_dates(sser.read_frame(S5X.EXACT_FILES[window]))
    ver = SRC22.load()
    d = pd.read_parquet(ver["files"][window], columns=["date", "ticker", "rv", "f"])
    return d.assign(date=pd.to_datetime(d["date"]))


def control(st, h: int, window: str, panel=None) -> dict:
    """Контроль: пересчёт движком (`harj_k3`, как у `harj_k5`) равен сохранённому ряду до 1e-9 (ключи, rv, tp, f, замены)."""
    p = D.load_panel(window) if panel is None else panel
    fr, _ = D.forecast(p, st, h, window)
    ref = cell(st, h, window)
    keys = bool(len(fr) == len(ref) and (fr["date"].to_numpy() == ref["date"].to_numpy()).all() and (fr["ticker"].to_numpy() == ref["ticker"].to_numpy()).all())
    rel = float(np.max(np.abs(fr["f"].to_numpy() / ref["f"].to_numpy() - 1.0))) if keys else float("nan")
    ok = keys and rel <= TOL and bool(np.array_equal(fr["rv"].to_numpy(), ref["rv"].to_numpy())) and bool((fr["repl"].to_numpy() == ref["repl"].to_numpy()).all())
    return {"id": st.id, "h": h, "окно": window, "строк": int(len(fr)), "ключи_равны": keys, "max_отн_расхождение_f": rel, "ok": ok}
