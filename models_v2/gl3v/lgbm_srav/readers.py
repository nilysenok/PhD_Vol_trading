"""Чтение готовых рядов (обучений нет): sha256 файла — до чтения данных; предикат date < 2026-03-02 — при чтении; вторая страховка — отказ."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from . import spec
from .spec import SravError

COLS = ["date", "ticker", "rv", "f"]


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def guard(d: pd.DataFrame, name: str) -> pd.DataFrame:
    """Отказ, если в кадре есть дата отложенной выборки (>= 2026-03-02)."""
    if len(d) and pd.to_datetime(d["date"]).max() >= spec.FORBIDDEN_FROM:
        raise SravError(f"{name}: прочитана дата {pd.to_datetime(d['date']).max().date()} >= 2026-03-02 (отложенная выборка)")
    return d


def clip(d: pd.DataFrame) -> pd.DataFrame:
    """Годы даты 2017–2025 (full проекта); порядок и сброс индекса."""
    d = d.copy()
    d["date"] = pd.to_datetime(d["date"])
    y = d["date"].dt.year
    return d[(y >= spec.FIRST_YEAR) & (y <= spec.LAST_YEAR)].reset_index(drop=True)


def read_checked(p: Path, sha: str | None, name: str, columns: list | None = None) -> tuple[pd.DataFrame, str]:
    """sha файла (если задан) — до чтения; затем чтение столбцов (по умолчанию четыре) с предикатом по дате; страховка `guard`."""
    got = sha256(p)
    if sha is not None and got != sha:
        raise SravError(f"{name}: sha256 файла {got} не равен записанному {sha}; данные не читались")
    d = pd.read_parquet(p, columns=columns or COLS, filters=[("date", "<", spec.FORBIDDEN_FROM)])
    return clip(guard(d, name)), got


def _sha_of(row: dict) -> str:
    sid = row["series_id"]
    if not sid.startswith("sha256:") or len(sid) != 7 + 64:
        raise SravError(f"{row['id']}: в series_id нет sha256: {sid!r}")
    return sid[7:]


def load_session(row: dict, base: Path = spec.REPO) -> tuple[list, list]:
    """Ряд версии сессии: sha из `series_id` (`sha256:<64 hex>`)."""
    rel = row["path"]
    d, got = read_checked(Path(base) / rel, _sha_of(row), row["id"])
    return [d], [(rel, got)]


def load_session_seeds(row: dict, base: Path = spec.REPO) -> tuple[list, list]:
    """Ряд версии сессии по зёрнам (H5-7.SREZ): кадр на зерно (date, ticker, rv, f = столбец `G_s<зерно>`); столбцы F_s*, w_s*, tp не читаются."""
    rel = row["path"]
    d, got = read_checked(Path(base) / rel, _sha_of(row), row["id"], ["date", "ticker", "rv"] + [f"{spec.SEED_PREFIX}{s}" for s in spec.SEEDS])
    return [d[["date", "ticker", "rv"]].assign(f=d[f"{spec.SEED_PREFIX}{s}"].to_numpy(float)) for s in spec.SEEDS], [(rel, got)]


def fix_entry(row: dict) -> dict:
    """Единственная версия манифеста FIX с данными id и КЛ."""
    j = json.loads((spec.FIX_DIR / f"FIX_h{row['h']}.json").read_text(encoding="utf-8"))
    got = [v for v in j["versions"] if v["series_id"] == row["series_id"] and v["kl"] == row["kl"]]
    if len(got) != 1:
        raise SravError(f"FIX_h{row['h']}: версий {row['series_id']}/{row['kl']} — {len(got)}, нужна одна")
    return got[0]


def load_fix(row: dict, root: Path = spec.GL3V_ROOT) -> tuple[list, list]:
    """Версия манифеста FIX: файлы окна full (на зерно — склейка dev + добавка), sha каждого — манифеста, затем КЛ по закрытым парам."""
    from ..t2019 import calc as t19calc  # формула КЛ — одна, не копируется
    v = fix_entry(row)
    frames, files = [], []
    for grp in v["files_by_window"]["full"]:
        parts = []
        for rel in grp:
            d, got = read_checked(Path(root) / rel, v["series"][rel], f"{row['id']}:{rel}")
            parts.append(d)
            files.append((rel, got))
        frames.append(pd.concat(parts, ignore_index=True))
    if row["kl"] != "KL0":
        frames = [clip(guard(f, row["id"])) for f in t19calc.calibrate_raw(frames, int(row["h"]), row["kl"])]
    return frames, files


def load_lgbm(row: dict, repo: Path = spec.REPO, gl3v: Path = spec.GL3V_ROOT) -> tuple[list, list]:
    if row["src"] == "session":
        return load_session(row, repo)
    return load_session_seeds(row, repo) if row["src"] == "session_seeds" else load_fix(row, gl3v)


def load_harj(h: int, root: Path = spec.HARJ_ROOT, src: dict | None = None) -> tuple[pd.DataFrame, str]:
    """Ряд HAR-J K11.Jl15: sha256 из README (HARJ_SRC.csv) — до чтения; читается только date, ticker, rv, f."""
    r = (src or spec.harj_src())[h]
    return read_checked(Path(root) / r["file"], r["sha256"], f"HARJ h{h}")
