"""Загрузка сохранённых рядов версии: только чтение, дата прогноза ≤ 2025-12-31 фильтром при чтении (строки 2026 не материализуются)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd

from ..common import fix_h_src
from . import spec


class NoSeries(Exception):
    """Ряда нет: сообщение — причина."""


HYB_CHANNELS = {"f_H", "f_X", "f_L", "f_B0", "f_F", "f_D1r", "f_C1k"}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return str(Path(os.path.abspath(path)).relative_to(spec.ROOT))


def read_frames(path: Path) -> list:
    """Файл ряда -> кадры (date, ticker, rv, f) по зёрнам: столбцы `f_s<i>` (калиброванный файл) дают по кадру на зерно, иначе один кадр."""
    p = Path(path)
    if not p.exists():
        raise NoSeries(f"нет файла {rel(p) if p.is_absolute() and spec.ROOT in p.parents else p}")
    d = pd.read_parquet(p, filters=[("date", "<=", pd.Timestamp(f"{spec.LAST}-12-31"))])
    rv = next((c for c in ("rv", "y", "rv_actual") if c in d.columns), None)
    seeds = [c for c in d.columns if c.startswith("f_s") and c[3:].isdigit()]
    if seeds:
        fcols = sorted(seeds)
    elif HYB_CHANNELS <= set(d.columns):
        fcols = ["f_F"]  # ряд гибрида T4C4K: каналы f_H, f_X, f_L, f_B0, f_F, f_D1r, f_C1k; прогноз гибрида — f_F
    else:
        fcols = [c for c in ("f", "F", "rv_pred") if c in d.columns][:1]
    if rv is None or not fcols:
        raise NoSeries(f"неизвестная схема ряда {p.name}: нет столбца цели или столбца прогноза (столбцы: {', '.join(map(str, d.columns))})")
    out = []
    for c in fcols:
        x = d.rename(columns={rv: "rv_", c: "f_"})[["date", "ticker", "rv_", "f_"]].rename(columns={"rv_": "rv", "f_": "f"}).copy()
        x["date"] = pd.to_datetime(x["date"])
        out.append(x[x["date"].dt.year.between(2017, spec.LAST)].reset_index(drop=True))
    return out


def version_files(v: dict) -> list:
    """Файлы окна full версии манифеста: `.full.` (калиброванный или полный ряд) → иначе файлы без `.dev.` → иначе по образцам имён ряда."""
    paths = [spec.ROOT / p for p in v["series"]]
    full = [p for p in paths if ".full." in p.name and ".dev." not in p.name]
    if full:
        return full
    nodev = [p for p in paths if ".dev." not in p.name]
    if nodev:
        return [_full_sibling(p, v["series_id"]) for p in nodev]  # FIX может назвать файл dev без метки (T3c3.F3 h = 22)
    return fix_h_src.raw_files(v["series_id"], v["h"])


def _full_sibling(p: Path, sid: str) -> Path:
    """Рядом лежит файл `<id>.full.…` с тем же образцом имени — берётся он (файл без метки в манифесте — окно dev)."""
    cand = p.with_name(p.name.replace(sid, sid + ".full", 1))
    return cand if ".full." not in p.name and cand.exists() else p


def version_frames(files: list) -> list:
    """Кадры версии по зёрнам из списка файлов (рабочий вход — пути из снимка)."""
    fr = []
    for f in files:
        fr += read_frames(spec.ROOT / f)
    if not fr:
        raise NoSeries("у версии нет файлов ряда")
    return fr


def m7_files(model: str, h: int) -> list:
    return [rel(spec.DATA / spec.M7_FILES[model].format(h=h))]
