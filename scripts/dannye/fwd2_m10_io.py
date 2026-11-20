#!/usr/bin/env python3
"""Вспомогательное для загрузчика нового раунда (E1, Ж-302): пути, правила готовности дня, манифест, атомарная запись, сверка кадров.
Ничего не ходит в сеть. Старые загрузчики (fwd_sber_m10, fwd_mkt_m10) только импортируются, не правятся."""
import datetime as dt
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fwd_mkt_m10 as M  # noqa: E402
import fwd_sber_m10 as S  # noqa: E402

ROOT, OUT = S.ROOT, S.ROOT / "data/fwd2"
INSTRUMENTS = ("SBER",) + M.INSTRUMENTS
FROM_MIN, FWD_LAST = dt.date(2026, 11, 3), dt.date(2026, 11, 10)
MAIN_END, NEED_BAR, MIN_DELAY = "18:50", "18:40", 10
PRICE = ["open", "high", "low", "close", "value"]
KEYS = ["secid", "day", "kind", "sha256", "rows", "first_begin", "last_begin", "loaded_at", "pages", "delay_min", "loader_sha256", "prev"]
EMPTY_SHA = hashlib.sha256(b"").hexdigest()


class Refusal(Exception):
    """Отказ до записи: ничего на диск не пишется."""


def moscow_now() -> dt.datetime:
    """Часы биржи (begin свечей ISS — московское время), наивное время."""
    from zoneinfo import ZoneInfo
    return dt.datetime.now(ZoneInfo("Europe/Moscow")).replace(tzinfo=None)


def fwd_path(secid: str) -> Path:
    """Файл раунда Ж-248 (data/fwd/*) — только чтение."""
    return S.OUT / "SBER_m10_fwd.parquet" if secid == "SBER" else M.OUT / f"{secid}_m10_fwd.parquet"


def day_path(out: Path, secid: str, day: dt.date, kind: str) -> Path:
    return out / secid / f"{secid}_{day.isoformat()}_{kind}.parquet"


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def day_bars(df: pd.DataFrame, day: dt.date) -> pd.DataFrame:
    return df[df["begin"].dt.normalize() == pd.Timestamp(day)].reset_index(drop=True)


def main_part(bars: pd.DataFrame, day: dt.date) -> pd.DataFrame:
    return bars[bars["begin"] <= pd.Timestamp(f"{day.isoformat()} {MAIN_END}")].reset_index(drop=True)


def has_need_bar(bars: pd.DataFrame, day: dt.date) -> bool:
    return bool((bars["begin"] == pd.Timestamp(f"{day.isoformat()} {NEED_BAR}")).any())


def main_due(day: dt.date, delay_min: int) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(18, 50)) + dt.timedelta(minutes=delay_min)


def full_due(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day + dt.timedelta(days=1), dt.time(0, 0))


def diff_frames(a: pd.DataFrame, b: pd.DataFrame, limit: int = 3) -> list:
    """Побарная сверка всех столбцов и типов: пусто — тождественны."""
    if a.reset_index(drop=True).equals(b.reset_index(drop=True)):
        return []
    out = []
    if list(a.columns) != list(b.columns) or list(a.dtypes) != list(b.dtypes):
        out.append(f"схема: {dict(a.dtypes.astype(str))} против {dict(b.dtypes.astype(str))}")
    ia, ib = a.set_index("begin"), b.set_index("begin")
    for name, x in (("лишние слева", ia.index.difference(ib.index)), ("лишние справа", ib.index.difference(ia.index))):
        if len(x):
            out.append(f"{name}: {len(x)} бар., первые {[str(t) for t in x[:limit]]}")
    for t in ia.index.intersection(ib.index):
        ra, rb = ia.loc[t], ib.loc[t]
        bad = [k for k in ia.columns if k in ib.columns and not (ra[k] == rb[k] or (pd.isna(ra[k]) and pd.isna(rb[k])))]
        if bad:
            out.append(f"{t}: {bad} {[(ra[k], rb[k]) for k in bad]}")
        if len(out) >= limit + 2:
            break
    return out or ["кадры различны (порядок или индекс)"]


def manifest_path(out: Path) -> Path:
    return out / "manifest.jsonl"


def manifest_read(out: Path):
    """(строки, байты). Нечитаемая строка или обрыв без \\n — ValueError."""
    p = manifest_path(out)
    raw = p.read_bytes() if p.exists() else b""
    if raw and not raw.endswith(b"\n"):
        raise ValueError("манифест: последняя строка без перевода строки")
    return [json.loads(x) for x in raw.decode("utf-8").splitlines()], raw


def manifest_append(out: Path, row: dict) -> None:
    """Только дописывание; prev = sha256 всех прежних байт (цепочка: правка старой строки видна)."""
    _, raw = manifest_read(out)
    row = {**row, "prev": sha_bytes(raw) if raw else EMPTY_SHA}
    line = (json.dumps({k: row[k] for k in KEYS}, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(manifest_path(out), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def write_atomic(path: Path, df: pd.DataFrame) -> None:
    """Файл дня создаётся целиком (tmp → rename) и только если его нет."""
    if path.exists():
        raise Refusal(f"файл дня уже есть, перезапись запрещена: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


class Lock:
    """Один писатель: flock на out/.lock."""
    def __init__(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        self.f = open(out / ".lock", "w")

    def __enter__(self):
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Refusal("другой писатель держит data/fwd2/.lock") from None
        return self

    def __exit__(self, *a):
        self.f.close()
