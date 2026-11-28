"""Строки сравнений итоговой статистики (Р4-DMF, `DMF_CARD.md` §2–3): ряды гибрида, эталоны (наиболее точные версии (59)), расширенные модели, первоначальные ряды.

Только чтение сохранённых рядов. Строки ≥ 2026 не читаются (фильтр при чтении). Гибрид h = 5, 22 — резерв (47) через `tek_rows`.
"""
from __future__ import annotations

import pandas as pd

from ..common import evalq, m17
from ..common import m17_series as ms
from ..common.data import ROOT
from . import final_stat as FS
from . import ni_fix, tek_rows
from . import series as S
from .core import pair_losses, require_years

T4K = ROOT / "data/regen/gl3v/T4/T4C4K.full_h1.parquet"
LGB22 = tek_rows.LGB22  # full-файл версии T3c3.F3 (общий с резервом h22, (67))
HYBRID_FULL = {1: (T4K, "f_F", "T4C4K.F: D1 над B0 = L (ступень D1 принята на dev цикла 2), ключи FIX")}  # h5, h22 — резерв из карточки цикла 4
OVERRIDE = tek_rows.OVERRIDE
BASES = ("HAR-J", "XGBoost", "LightGBM")
HYP_OF = {"HAR-J": "H1.4", "XGBoost": "H1.5", "LightGBM": "H1.6"}
NEW_OLD = {"HAR-J": ("H1.1", "har"), "XGBoost": ("H1.2", "xgboost"), "LightGBM": ("H1.3", "lightgbm")}
PRINTED_HYB = "hybrid_adaptive"


def input_files() -> dict:
    """Файлы входов вне манифестов FIX: sha записывается в снимок при `--write`."""
    return {str(p.relative_to(ROOT)): p for p in (T4K, LGB22, tek_rows.RES.CARD)}


def read_hybrid_file(path, col: str) -> pd.DataFrame:
    d = pd.read_parquet(path, filters=[("date", "<=", pd.Timestamp(f"{S.LAST}-12-31"))])
    out = d.rename(columns={col: "f"})[["date", "ticker", "rv", "f"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    return out[out["date"].dt.year.between(2017, S.LAST)].reset_index(drop=True)


def hybrid(h: int, window: str) -> tuple:
    """(кадры гибрида, подпись): h = 1 — ряд `T4C4K.full_h1`; иначе резерв (47)."""
    if h in HYBRID_FULL:
        path, col, sig = HYBRID_FULL[h]
        return [read_hybrid_file(path, col)], sig
    return tek_rows.hybrid(h, window)


def is_reserve(sig: str) -> bool:
    return sig.startswith("резерв")


def base_frames(h: int, model: str, window: str) -> tuple:
    """(кадры, id версии): наиболее точная версия модели (59) по `ni_fix.most_accurate`; full-файл LightGBM h22 — по `OVERRIDE`."""
    v = ni_fix.most_accurate(h, model)
    over = OVERRIDE.get((h, v["series_id"], v["kl"]))
    frames = [S.read_frame(over)] if (over and window == "full") else S.version_frames(v, window)
    return frames, f"{v['series_id']} ({v['kl']})"


def printed(name: str, h: int) -> list:
    return [S.read_frame(ms.WF / f"{name}_h{h}_annual.parquet")]


def keys_gap(fa: list, fb: list) -> str | None:
    """Ключи (дата, бумага) при rv > 0 совпадают полностью, иначе текст причины (пересечение молча не берётся)."""
    def keys(fr):
        d = fr[0]
        return set(map(tuple, d.loc[d["rv"] > 0, ["date", "ticker"]].to_numpy().tolist()))
    a, b = keys(fa), keys(fb)
    if a == b:
        return None
    return f"ключи различаются: новых {len(a)}, первоначальных {len(b)}, общих {len(a & b)}"


def compare(meta: dict, new, old, h: int, window: str, strict: bool = False, keep_L: bool = False) -> dict:
    """Одна строка сравнения: `new`, `old` — функции без аргументов (кадры); нет ряда, года окна, ключи или цель различаются — `data = "нет"` с причиной."""
    row = dict(meta, h=h, window=window)
    try:
        fa, fb = new(), old()
        gap = keys_gap(fa, fb) if strict else None
        if gap:
            raise S.NoSeries(gap)
        L = pair_losses(fa, fb, h, window)
        require_years(L, window)
    except (S.NoSeries, evalq.KeyMismatch, m17.M17Refusal) as e:
        return row | {"data": "нет", "note": f"цель или ключи не совпали: {e}" if isinstance(e, evalq.KeyMismatch) else str(e)}
    row |= {"data": "да"} | FS.pair_stats(L, h)
    return row | {"_L": L} if keep_L else row


def plan(h: int, window: str) -> list:
    """Сравнения горизонта и окна: основное (3), расширенное (3); на full — ещё «новая против первоначальной» (H1.1–H1.3, H1.7)."""
    hy, sig = hybrid(h, window)
    res = is_reserve(sig)
    rows = []
    for m in BASES:
        bf, bid = base_frames(h, m, window)
        v = ni_fix.most_accurate(h, m)  # версия и КЛ базы — в Ж1 столбцами (Р4-STATKL)
        meta = {"family": "main", "hyp": HYP_OF[m], "base": f"{m}: {bid}", "base_id": v["series_id"], "base_kl": v["kl"], "model": m, "hybrid": sig, "reserve": res}
        rows.append(compare(meta, lambda: hy, lambda bf=bf: bf, h, window, keep_L=(window == "full")))
    for key, lab in tek_rows.EXT:
        meta = {"family": "extended", "hyp": f"ext:{key}", "base": lab, "model": key, "hybrid": sig, "reserve": res}
        rows.append(compare(meta, lambda: hy, lambda key=key: S.current(key, h), h, window))
    if window == "full":
        rows += plan_new_old(h, hy, sig, res)
    return rows


def plan_new_old(h: int, hy: list, sig: str, res: bool) -> list:
    out = []
    for m, (hyp, name) in NEW_OLD.items():
        nf, bid = base_frames(h, m, "full")
        meta = {"family": "new_old", "hyp": hyp, "base": f"первоначальный {m} (печатный ряд)", "model": m, "hybrid": f"{m}: {bid}", "reserve": False}
        out.append(compare(meta, lambda nf=nf: nf, lambda name=name: printed(name, h), h, "full", strict=True))
    meta = {"family": "new_old", "hyp": "H1.7", "base": "первоначальный гибрид V1 (печатный ряд)", "model": "hybrid", "hybrid": sig, "reserve": res}
    out.append(compare(meta, lambda: hy, lambda: printed(PRINTED_HYB, h), h, "full", strict=True))
    return out


def all_rows() -> list:
    """Все строки сравнений (dev — основное и расширенное; full — все семейства) с поправкой Холма по объявленному семейству."""
    rows = [r for w in ("dev", "full") for h in (1, 5, 22) for r in plan(h, w)]
    FS.adjust(rows)
    return rows
