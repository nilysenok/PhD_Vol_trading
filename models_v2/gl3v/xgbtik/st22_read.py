"""Читатель слоёв st16 для общей обёртки отчёта (лист Л8, п. 1). Ячейка слоя хранит прогноз по формам — столбцы `f_<форма>` (и параметры `pa_`, `pb_`), а не `yhat` / `s2_*`;
`ocenka.form_frames` такие строки не понимает. Внутри `with layered_reader()`: `ocenka.read_stage` читает ячейки слоя (только h22, фильтр по дате цели при чтении), `ocenka.form_frames`
строит ряд формы прямо из `f_<форма>` (без поправки на дисперсию: слой уже применён к ряду своей формы). Остальные ступени — прежние функции, `strict` передаётся им как раньше.
Выход из `with` возвращает обе функции как были. Числа не округляются и не заменяются: форма без столбца в кадр не входит (наличие формы проверяет `st22_stages.forms_of` до открытия).
"""
from __future__ import annotations

from contextlib import contextmanager

import pandas as pd

from models_v2.gl3v.common import data

from . import ocenka, st22_stages as S, store
from .consts import CELLS


def read_layered(stage: str, h: int, years, tmax, root=CELLS):
    """Строки ячеек слоя за якоря `years` (None — ячейки не готовы или h не h22); `tmax` — отсечка по дате цели при чтении parquet."""
    if h not in S.hs_of(stage):
        return None
    flt = [("tdate", "<=", tmax)] if tmax is not None else None
    parts = []
    for y in years:
        for t in data.TICKERS:
            pq_, js = store.paths(stage, t, h, y, root)
            if not (pq_.exists() and js.exists()):
                return None
            parts.append(pd.read_parquet(pq_, filters=flt))
    return pd.concat(parts, ignore_index=True)


def layered_frames(rows: pd.DataFrame) -> dict:
    """{форма: (date, ticker, rv, f)} из столбцов f_<форма> в порядке `ocenka.FORMS`."""
    return {n: pd.DataFrame({"date": rows["date"], "ticker": rows["ticker"], "rv": rows["rv"], "f": rows[f"f_{n}"]}) for n in ocenka.FORMS if f"f_{n}" in rows}


@contextmanager
def layered_reader():
    read0, frames0 = ocenka.read_stage, ocenka.form_frames

    def read_stage(stage, h, years, tmax, root=CELLS, **kw):
        return read_layered(stage, h, years, tmax, root) if S.layered(stage) else read0(stage, h, years, tmax, root, **kw)

    def form_frames(rows):
        return layered_frames(rows) if "f_exp" in rows else frames0(rows)

    read_stage._st6 = getattr(read0, "_st6", False)  # `otchet_metrika.read_rows` передаёт strict только обёрткам st6
    ocenka.read_stage, ocenka.form_frames = read_stage, form_frames
    try:
        yield
    finally:
        ocenka.read_stage, ocenka.form_frames = read0, frames0
