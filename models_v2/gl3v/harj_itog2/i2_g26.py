"""HARJ-ITOG2: ряды якоря 2026 (прогнозы 2026 года, дата цели не позже 03.02.2026) — для периода «до 03.02.2026». Базовая и версии сравнения считаются движком `harj_pod` тем же вызовом, что в `harj_gl3.g3_god2026` (движок не правится;
импорт `harj_gl3` — внутри функций: `harj_gl3` сам импортирует `harj_itog2`). Версия «по рядам» (параметр сборки) читает готовые ряды 2026 из каталога. Панель — основная, до 03.02.2026 (`g3_ohrana.read_panel`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import i2_period as P, i2_spec as S

STORED = "{vid}.Y2026_h{h}.parquet"


def engine(c, panel: pd.DataFrame = None) -> dict:
    """{h: кадр движка (`yhat, lo, hi, mean, cat, f_nof`…)} прогнозы 2026 года клетки `c`; обучение якоря и границы проверяет `g3_god2026.check_anchor`; даты после 03.02.2026 — отказ."""
    from models_v2.gl3v.harj_gl3 import g3_god2026 as G, g3_ohrana as O  # noqa: PLC0415

    p = O.read_panel() if panel is None else panel
    out = {}
    for h in S.HORIZONS:
        fr, info = G.run_anchor(p, c, h, P.Y26)
        G.check_anchor(info, P.Y26)
        out[h] = P.rows26(fr[fr["date"].dt.year == P.Y26])
    return out


def stored(folder, vid: str) -> dict:
    """{h: кадр} из `folder/{vid}.Y2026_h{h}.parquet`; нет файла — понятная ошибка (ряды 2026 версии не посчитаны)."""
    out = {}
    for h in S.HORIZONS:
        f = folder / STORED.format(vid=vid, h=h)
        if not f.exists():
            raise FileNotFoundError(f"нет ряда 2026: {f} (для периода до 03.02.2026 нужен якорь 2026 версии {vid})")
        out[h] = P.rows26(pd.read_parquet(f))
    return out


def control(Z26: dict, folder) -> dict:
    """Пересчёт движком равен выложенным рядам 2026 (`harj_gl3`, `data/regen/gl3v/HARJ/GLAVA3`): ключи и признак замены равны, f — до 1e-12."""
    res = {}
    for h in S.HORIZONS:
        ref = pd.read_parquet(folder / STORED.format(vid=S.SEL_ID, h=h)).sort_values(["ticker", "date"]).reset_index(drop=True)
        d = Z26[h].sort_values(["ticker", "date"]).reset_index(drop=True)
        same = len(d) == len(ref) and (d["ticker"].to_numpy() == ref["ticker"].to_numpy()).all() and (d["date"].to_numpy() == ref["date"].to_numpy()).all() and (d["repl"].to_numpy() == ref["repl"].to_numpy()).all()
        rel = float(np.max(np.abs(d["f"].to_numpy() / ref["f"].to_numpy() - 1.0))) if same else float("nan")
        res[f"y2026.h{h}"] = {"ключи_и_замены_равны": bool(same), "max_отн_расхождение": rel, "строк": int(len(d)), "ok": bool(same and rel <= S.TOL)}
    return res
