"""Слой K1 для H22-18.ENSK1 в тесте 2019: свод Д8 (реестр < 2019-12-31), бары `begin < 2019-12-31`, g² по строкам кадра. Функции слоя — `lgbm_h22k` без правки.

Единицы VTBR (цены баров скорректированы провайдером ×5000) — константа `UNITS_CONST`, дата консолидации не читается (> 2019-12-30): все события окна — «до». Календарь, видимый на d,
для последних 22 сессий года даты цели не имеет (известность с 1 января года): категория неизвестна, g² = 0 — как в общем ряду.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2 import daily as DL
from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22k import events as EVT, layer
from models_v2.gl3v.lgbm_h22k import window as WK
from models_v2.gl3v.lgbm_t19 import cut
from models_v2.gl3v.t4k1 import events as K

FUTURE = pd.Timestamp("2099-01-01")
UNITS_CONST = {"VTBR": 5000.0}


def load_events(ext: Path, log: list | None = None) -> pd.DataFrame:
    """Свод Д8 (строгий набор): реестр < 2019-12-31; единицы — `t4k1.events.fix_units`, дата консолидации VTBR задана константой."""
    ev, _ = EVT.stream_svod(ext, cut.LIMIT)
    src = EVT.stream_sverka(ext, cut.LIMIT)
    ev = K.strict_set(ev, K.aggregator_only(K.source_rows(chitat=lambda: src, read_end=cut.LIMIT)))
    fac = [(t, FUTURE, k) for t, k in UNITS_CONST.items()]
    if len(ev) and pd.to_datetime(ev["record_date"]).max() > cut.LAST:
        raise cut.CutError("свод: реестр позже 2019-12-30")
    return K.fix_units(ev.assign(dps_raw=ev["dps"]), fac)


def closes(ext: Path, log: list | None = None) -> pd.DataFrame:
    """Закрытие основной сессии (ticker, date, close): бары `begin < 2019-12-31` (предикат pyarrow)."""
    out = []
    for t in load.TICKERS:
        p = Path(ext) / WK.BARS_REL.format(t)
        b = ds.dataset(p).to_table(columns=["begin", "close"], filter=ds.field("begin") < cut.LIMIT.to_pydatetime()).to_pandas()
        if len(b) and b["begin"].max() >= cut.LIMIT:
            raise cut.CutError(f"{t}: бар за границей чтения")
        m = DL.main_session(b.sort_values("begin"))
        c = m.groupby(m["begin"].dt.normalize())["close"].last()
        out.append(pd.DataFrame({"ticker": t, "date": c.index, "close": c.to_numpy(float)}))
        if log is not None:
            log.append({"file": WK.BARS_REL.format(t), "max_begin": str(b["begin"].max())})
    return pd.concat(out, ignore_index=True)


def g2(ext: Path, e, P: pd.DataFrame, log: list | None = None) -> np.ndarray:
    """g² слоя K1 по строкам кадра среды `e` (события с объявлением ≤ d, цена P_d, дата цели по календарю на d); P — панель ≤ 2019-12-30 (сессии для дат гэпа)."""
    cut.check_panel(P)
    evg = EVT.with_gap(load_events(ext, log), np.unique(P["date"].to_numpy("datetime64[ns]")))
    tp = layer.target_rows(e.days, e.dates_u, e.codes)
    D = e.D
    return layer.g2_rows(D["date"].to_numpy("datetime64[ns]"), D["ticker"].to_numpy(), tp, evg, closes(ext, log))
