"""Строки текущей матрицы сравнений (Р4-STAT, п. 6): ряды гибрида, рекомендованные версии, расширенные модели; технический прогон модуля, не вывод по H1.

Канал гибрида — блок `hybrid` манифеста FIX_h<h>.json (выпуск R8, Р7-FIX8, `common/fix_h_hyb.py`): файл ряда, столбцы гибрида и базы B0, подпись — из манифеста, констант id у потребителя нет (одно определение канала).
Выпуск R8: h1 — HH½, h5 — P5½, h22 — M22 (цикл 8, (114)); все три приняты на dev, «резерв» по (47) нет. Резерв HAR-C h5 (`frame.ref`) остаётся справочной строкой, не каналом гибрида.
Блок читается из активного снимка (`series.use_snapshot`: `<h>.hybrid` или `extra.hybrid`), иначе из живого манифеста.
"""
from __future__ import annotations

import pandas as pd

from ..common import fix_h_hyb as HB
from ..common.data import ROOT
from . import res as RES
from . import series as S

LGB22 = ROOT / "data/regen/gl3v/T3/T3c3.F3.full.h22.s0.parquet"  # full-файл версии T3c3.F3: в FIX_h22.json перечислен только dev-файл
OVERRIDE = {(22, "T3c3.F3", "KL0"): LGB22}


def reserve(h: int) -> tuple:
    """(id ряда, КЛ, модель) резерва h = 5, 22 — F цикла 4 (67), из `C4_CARD.md`."""
    return RES.reserve(h)


def reserve_frames(h: int, window: str) -> list:
    """Кадры резерва: версия манифеста FIX; full-файл версии, если в манифесте только dev (`OVERRIDE`)."""
    sid, kl, _ = reserve(h)
    over = OVERRIDE.get((h, sid, kl))
    return [S.read_frame(over)] if (over and window == "full") else S.version_frames(S.find_version(h, sid, kl), window)
BASES = (("HAR-J", "HAR-J"), ("XGBoost", "XGBoost"), ("LightGBM", "LightGBM"))
EXT = (("gjr", "GJR-GARCH (M7-GJRZ)"), ("lstm", "LSTM (M7)"), ("gru", "GRU (M7)"))


def hybrid_block(h: int) -> dict:
    """Блок `hybrid` манифеста FIX_h<h>.json: из активного снимка (класс № 178), иначе из живого манифеста; нет блока с описанием канала (`frame`) — NoSeries."""
    snap = S._SNAP  # noqa: SLF001
    b = None
    if snap is not None:
        b = (snap.get(str(h)) or {}).get("hybrid") or ((snap.get("extra") or {}).get("hybrid") or {}).get(str(h))
    if b is None:
        b = S._live(h).get("hybrid")  # noqa: SLF001
    if not b or "frame" not in b:
        raise S.NoSeries(f"FIX_h{h}.json: нет блока hybrid с описанием канала (`frame`): выпуск R8")
    return b


def read_hybrid(h: int, which: str = "f") -> pd.DataFrame:
    """Кадр канала гибрида h из манифеста: `which` — «f» (гибрид), «base» (B0) или «ref» (справочный ряд, h = 5: резерв HAR-C); читаются годы ≤ последнего."""
    return HB.frame(hybrid_block(h), which, S.LAST)


def hybrid_files(h: int, root=ROOT) -> dict:
    """{путь от корня: путь} файлов ряда канала гибрида (для sha в снимке входов)."""
    return {p: root / p for p in hybrid_block(h)["series"]}


def hybrid(h: int, window: str) -> tuple:
    """(кадры гибрида, подпись); нет ряда — S.NoSeries. Единственное место определения ряда гибрида (общее с `final_rows`): канал и подпись — из блока `hybrid` манифеста."""
    return [read_hybrid(h)], HB.label(hybrid_block(h))


def base_version(h: int, model: str) -> dict:
    """Рекомендованная версия модели из `FIX_h<h>.json` (не `extra:`)."""
    got = [v for v in S.fix_versions(h) if v["model"] == model and v["recommended"] and not v["role"].startswith("extra")]
    if not got:
        raise S.NoSeries(f"FIX_h{h}: нет рекомендованной версии {model}")
    return got[0]


def comparisons(h: int, window: str) -> list:
    """Описания сравнений горизонта и окна: (семейство, подпись базы, функция загрузки кадров базы)."""
    out = []
    for key, model in BASES:
        v = base_version(h, model)
        out.append(("main", f"{model}: {v['series_id']} ({v['kl']}), рекомендованная версия FIX", lambda v=v: S.version_frames(v, window)))
    for key, lab in EXT:
        out.append(("extended", lab, lambda key=key: S.current(key, h)))
    out.append(("h1x", "гибрид V1 печатный (диссертация)", lambda: S.current("hyb", h)))
    return out
