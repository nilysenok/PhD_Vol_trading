"""Загрузка готовых рядов в таблицы потерь строки: date, ticker, rv, year, a, tp. Обучений нет.

Источники: пакет рядов (`nh/ryady/`, сумма из `SHA256SUMS.txt` — до чтения), ряды ворот и прежних версий (`lgbm_nhsr.series`), HAR-J (`lgbm_nhp26.score` для строк 2026 года).
Потеря строки — `lgbm_h5a.score.table` (QLIKE `common.evalq`, у h5 среднее по зёрнам). Дата цели для чтения Б — из ряда HAR-J того же горизонта (как в `lgbm_nhsr`).
"""
from __future__ import annotations

import pandas as pd

from ..lgbm_h5a import score
from ..lgbm_nhp26 import score as p26
from ..lgbm_nhsr import series
from . import spec

SEEDS = (42, 43, 44)


class PrError(Exception):
    """Ряд не прошёл проверку: данные не используются."""


def sums() -> dict:
    """имя файла (относительно `nh/ryady/`) -> sha256 из `SHA256SUMS.txt`."""
    out = {}
    for ln in (spec.REPO / "docs/plany/lgbm/nh/ryady/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            h, n = ln.split(None, 1)
            out[n.strip().lstrip("*")] = h
    return out


def _ryady(name: str, cols: list) -> pd.DataFrame:
    sha = sums().get(name)
    if sha is None:
        raise PrError(f"{name}: нет в SHA256SUMS.txt")
    d, _ = series.read(spec.RYADY / name, cols, sha)
    return d


def table(frames: list, tp: pd.DataFrame) -> pd.DataFrame:
    """Потери строки по кадрам (date, ticker, rv, f) + дата цели из `tp` (date, ticker, tp); строка без даты цели — отказ."""
    L = score.table(frames, "f")
    t = tp.drop_duplicates(["date", "ticker"])[["date", "ticker", "tp"]]
    L = L.merge(t, on=["date", "ticker"], how="left")
    L["tp"] = pd.to_datetime(L["tp"])
    if L["tp"].isna().any():
        raise PrError("у строк нет даты цели в ряду HAR-J")
    if len(L) and (L["date"].max() > spec.LIMIT or L["tp"].max() > spec.LIMIT):
        raise PrError("дата позже 2026-02-03")
    return L


def harj(h: int) -> pd.DataFrame:
    """HAR-J K14.W62: full 2017–2025 (sha по записке) плюс строки 2026 года."""
    full = series.harj(h)["frames"][0]
    y26 = p26.harj_frame(h, True)[["date", "ticker", "rv", "f", "tp"]]
    return pd.concat([full[["date", "ticker", "rv", "f", "tp"]], y26], ignore_index=True)


def _y2026(code: str, seeds: bool = False) -> list:
    if seeds:
        z = _ryady("ryady_2026/LGBM_NH_ZERNA_Y2026_h5.parquet", ["date", "ticker", "rv", "f", "seed"])
        return [z[z["seed"] == s].drop(columns="seed").reset_index(drop=True) for s in SEEDS]
    return [_ryady(f"ryady_2026/LGBM_NH_Y2026_{code}.parquet", ["date", "ticker", "rv", "f"])]


def new_full(code: str, tp: pd.DataFrame) -> pd.DataFrame:
    """Итоговая версия full + строки 2026 года (`ryady_2026`). code: h1 | h5 | h22 | h22k."""
    base = series.new_full(code)["frames"]
    ext = _y2026({"h22k": "h22k1"}.get(code, code), seeds=(code == "h5"))
    if len(base) != len(ext):
        raise PrError(f"{code}: кадров {len(base)} и {len(ext)}")
    cols = ["date", "ticker", "rv", "f"]
    return table([pd.concat([b[cols], e[cols]], ignore_index=True) for b, e in zip(base, ext)], tp)


def old_full(code: str, tp: pd.DataFrame) -> pd.DataFrame:
    return table(series.old_full(code)["frames"], tp)


def t19_frames(code: str) -> list:
    """Тест 2019 (строки 2019 года): h1 PO | P — пакет рядов; h5 N+O; h5T3 — `H5-T3.P.A` (зёрна, столбец G); h22 | h22k — вид P."""
    if code in ("h1PO", "h1P"):
        return series.h1_t19()[code]["frames"]
    if code == "h5T3":
        d, _ = series.read(spec.T3_FILE, ["date", "ticker", "rv", "G", "seed"])
        d = series.only_year(d, 2019)
        return [g.drop(columns="seed").rename(columns={"G": "f"}).reset_index(drop=True) for _, g in d.groupby("seed", sort=True)]
    return series.new_t19(code)["frames"]


def load() -> dict:
    """{('full', код, роль): L, ('t19', код, роль): L}; роль: new | harj | old (для full), new | harj (для теста 2019)."""
    out = {}
    for h, codes in ((1, ["h1"]), (5, ["h5"]), (22, ["h22", "h22k"])):
        hj = harj(h)
        out[("full", f"h{h}", "harj")] = table([hj], hj)
        for c in codes:
            out[("full", c, "new")] = new_full(c, hj)
            out[("full", c, "old")] = old_full(c, hj)
        hj19 = series.harj(h, t19=True)["frames"][0]
        out[("t19", f"h{h}", "harj")] = table([hj19], hj19)
        for c, (_, _, hh) in spec.T19.items():
            if hh == h:
                out[("t19", c, "new")] = table(t19_frames(c), hj19)
    return out
