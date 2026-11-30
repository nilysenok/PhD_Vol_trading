"""Загрузка сохранённых рядов для листа Р4-STAT: версии из `FIX_h*.json` и текущие ряды матрицы. Только чтение, без обучения; строки позже 2025 отбрасываются при чтении."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ..common import m17_series as ms
from ..common.data import ROOT
from ..kal import calc as kcalc, spec as kspec

LAST = 2025  # последний читаемый год
FIX = ROOT / "docs/otchety/gl3v/FIX"
STAT = ROOT / "docs/otchety/gl3v/STAT"


class NoSeries(Exception):
    """Ряда нет: сообщение — причина."""


def read_frame(path: Path) -> pd.DataFrame:
    """Файл ряда -> (date, ticker, rv, f): цель `rv` или `y`; прогноз `f_s0` (КЛ-файл), `f` или `F`. Строки вне 2017–2025 не читаются дальше."""
    if not Path(path).exists():
        raise NoSeries(f"нет файла {Path(path)}")
    d = pd.read_parquet(path, filters=[("date", "<=", pd.Timestamp(f"{LAST}-12-31"))])  # строки ≥ 2026 не материализуются
    rv = next(c for c in ("rv", "y", "rv_actual") if c in d.columns)
    f = next(c for c in ("f_s0", "f", "F", "rv_pred") if c in d.columns)
    out = d.rename(columns={rv: "rv", f: "f"})[["date", "ticker", "rv", "f"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    return out[out["date"].dt.year.between(2017, LAST)].reset_index(drop=True)


def read_frames(path: Path) -> list:
    """Кадры файла ряда по зёрнам (61): столбцы `f_s0, f_s1, …` — по кадру на зерно; иначе один кадр. Потери зёрен усредняются в `core.pair_losses`."""
    seeds = sorted(c for c in pq.read_schema(path).names if c.startswith("f_s") and c[3:].isdigit()) if Path(path).exists() else []
    if len(seeds) < 2:
        return [read_frame(path)]
    d = pd.read_parquet(path, filters=[("date", "<=", pd.Timestamp(f"{LAST}-12-31"))])
    rv = next(c for c in ("rv", "y", "rv_actual") if c in d.columns)
    out = []
    for c in seeds:
        f = d.rename(columns={rv: "rv", c: "f"})[["date", "ticker", "rv", "f"]].copy()
        f["date"] = pd.to_datetime(f["date"])
        out.append(f[f["date"].dt.year.between(2017, LAST)].reset_index(drop=True))
    return out


_SNAP: dict | None = None  # снимок входов FIX активного генератора (класс № 178): `fix_versions` читает его, а не живой манифест
SNAP_KEYS = ("h", "model", "role", "series_id", "kl", "recommended", "n_inputs", "series", "files_by_window")
HYB_KEYS = ("id", "h", "stage", "form", "special", "kl", "frame", "series")  # описание канала гибрида (блок `hybrid` манифеста R8), которое читают генераторы


def _live(h: int) -> dict:
    return json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))


def take_snapshot() -> dict:
    """Снимок входов из живых манифестов: sha файла манифеста, коммит заморозки, поля версий, которые читают генераторы STAT (М17 dev — в `numbers`), и описание канала гибрида (`hybrid`, выпуск R8): закрытый отчёт читает канал по снимку, не по живому манифесту (класс № 178)."""
    import hashlib  # noqa: PLC0415

    out = {}
    for h in (1, 5, 22):
        p = FIX / f"FIX_h{h}.json"
        d = _live(h)
        out[str(h)] = {"manifest_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "commit": d["commit"],
                       "versions": [{k: v[k] for k in SNAP_KEYS if k in v} | {"numbers": {"m17_dev": v["numbers"].get("m17_dev")}} for v in d["versions"]]}
        if d.get("hybrid", {}).get("frame"):
            out[str(h)]["hybrid"] = {k: d["hybrid"][k] for k in HYB_KEYS}
    return out


class use_snapshot:
    """Контекст: `fix_versions` читает снимок (None — живой манифест)."""

    def __init__(self, snap: dict | None):
        self.snap = snap

    def __enter__(self):
        global _SNAP
        self.prev, _SNAP = _SNAP, self.snap

    def __exit__(self, *a):
        global _SNAP
        _SNAP = self.prev


def fix_versions(h: int) -> list:
    """Версии манифеста FIX_h<h>.json (список словарей) или активного снимка."""
    return _SNAP[str(h)]["versions"] if _SNAP is not None else _live(h)["versions"]


def find_version(h: int, series_id: str, kl: str) -> dict:
    """Версия манифеста по (id ряда, КЛ); нет — NoSeries."""
    got = [v for v in fix_versions(h) if v["series_id"] == series_id and v["kl"] == kl]
    if not got:
        raise NoSeries(f"FIX_h{h}: нет версии {series_id} {kl}")
    return got[0]


def _kl_files(v: dict, window: str) -> list:
    """Файлы ряда версии с КЛ в готовом виде для окна: `KAL.*.<dev|full>.h<h>` или файл с `.<КЛ>.<окно>.` в имени (T1S.S1); нет — пусто."""
    paths = [ROOT / p for p in v["series"]]
    kal = [p for p in paths if "/KAL/" in str(p) and f".{window}." in p.name]
    named = [p for p in paths if f".{v['kl']}." in p.name and f".{window}." in p.name]
    return kal or named


def version_files(v: dict, window: str) -> list:
    """Файлы ряда версии для окна: калиброванная (КЛ ≠ КЛ0) — файл с КЛ, если он есть; иначе (и КЛ0) — исходные файлы зёрен."""
    kl = _kl_files(v, window) if v["kl"] != "KL0" else []
    own = [ROOT / p for p in v["series"] if "/KAL/" not in p]
    tagged = [p for p in own if f".{window}." in p.name]
    if v["kl"] == "KL0" and tagged and any(".dev." in p.name or ".full." in p.name for p in own if p not in tagged):
        own = tagged  # R8: файлы окон названы в имени (`T1s5.Z.K1E1.KL0.dev.h1`, `….full.h1`) — окно full читает только full-файл, не склейку с dev
    return kl or own


def calibrate_raw(frames: list, h: int, kl: str) -> list:
    """КЛ по закрытым парам (t⁺ ≤ d, `kal.calc`/`kal.pit`) на исходных кадрах зёрен: t⁺ — из панели full, как в `us/sel.py`; без переобучения."""
    P = kcalc._tp_table()[["date", "ticker", f"tp{h}"]]
    cell = kspec.Cell("BASE", "BASE", h, "BASE", False, kspec.NO5, ())
    out = []
    for f in frames:
        m = f.merge(P, on=["date", "ticker"], how="left").rename(columns={f"tp{h}": "tp"})
        if m["tp"].isna().any():
            raise NoSeries(f"h={h}: t⁺ не найдено для калибровки {kl}")
        out.append(kcalc.calibrate(m, kl, cell)[["date", "ticker", "rv", "f"]].reset_index(drop=True))
    return out


def version_frames(v: dict, window: str) -> list:
    """Кадры версии (по зёрнам) для окна dev | full с КЛ из манифеста (толкование (59)): файл зёрен в столбцах даёт кадр на каждое (61).
    КЛ ≠ КЛ0 без файла с КЛ (US.L4) — исходные ряды и КЛ по закрытым парам: единый путь для всех версий, сырой ряд под видом версии с КЛ не выдаётся."""
    fbw = v.get("files_by_window")
    if fbw:  # Р5-FIXV: файлы по окнам явно — на каждое зерно список файлов, склеиваемых по строкам (dev + добавка 2022–2025; full-файл целиком)
        frames = [pd.concat([read_frame(ROOT / p) for p in grp], ignore_index=True) for grp in fbw[window]]
        return calibrate_raw(frames, h_of(v), v["kl"]) if v["kl"] != "KL0" else frames
    frames = [f for p in version_files(v, window) for f in read_frames(p)]
    if v["kl"] != "KL0" and not _kl_files(v, window):
        frames = calibrate_raw(frames, h_of(v), v["kl"])
    return frames


def h_of(v: dict) -> int:
    """Горизонт версии: поле `h` манифеста; в старых снимках входов его нет — из имени файла ряда (`.h5.`, `_h5.`)."""
    if v.get("h") is not None:
        return int(v["h"])
    hs = {m.group(1) for p in v["series"] if (m := re.search(r"[._]h(\d+)[._]", Path(p).name))}
    if len(hs) != 1:
        raise NoSeries(f"{v.get('series_id')}: горизонт версии не определён ({sorted(hs)})")
    return int(hs.pop())


PRINT = {"har": "har", "hyb": "hybrid_adaptive"}  # печатные ряды диссертации (WF)
M7 = {"gjr": "GJRZ", "lstm": "LSTM", "gru": "GRU"}  # ряды M7 (как в `m17_series`: gjrz, lstm, gru)


def current(key: str, h: int) -> list:
    """Текущий расширенный ряд (M7: gjr, lstm, gru — full-файлы) или печатный (har, hyb); кадры по зёрнам, нет файла — NoSeries."""
    if key in M7:
        return [read_frame(ms.R / f"M7/M7-{M7[key]}-full_h{h}.parquet")]
    if key in PRINT:
        return [read_frame(ms.WF / f"{PRINT[key]}_h{h}_annual.parquet")]
    raise NoSeries(f"нет ряда {key}")
