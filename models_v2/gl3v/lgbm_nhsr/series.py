"""Чтение готовых рядов: sha256 — до чтения данных, предикат date <= 2026-02-03 — при чтении, вторая страховка — отказ.

Ряд = {"frames": [кадры date, ticker, rv, f (+tp)], "files": [(путь, sha)]}; у рядов по зёрнам кадр на зерно (потеря строки — среднее по зёрнам).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ..lgbm_nhc import bylo
from ..lgbm_srav import readers
from . import spec
from .spec import SravError

BOUND = spec.LIMIT + pd.Timedelta(days=1)
# метка versiya в рядах В33-RYADY (в файлах — с суффиксом `.T19`) → ключ вида
H1_KEYS = {"PO": "h1PO", "P": "h1P", "H1-N.OBA.PO.T19": "h1PO", "H1-N.OBA.P.T19": "h1P"}
SEEDS = tuple(f"G_s{s}" for s in (42, 43, 44))


def read(p: Path, columns: list, sha: str | None = None) -> tuple[pd.DataFrame, str]:
    got = readers.sha256(p)
    if sha is not None and got != sha:
        raise SravError(f"{p.name}: sha256 {got} не равен записанному {sha}; данные не читались")
    d = pd.read_parquet(p, columns=columns, filters=[("date", "<", BOUND)])
    d["date"] = pd.to_datetime(d["date"])
    if len(d) and d["date"].max() > spec.LIMIT:
        raise SravError(f"{p.name}: прочитана дата {d['date'].max().date()} позже {spec.LIMIT.date()}")
    return d, got


def only_year(d: pd.DataFrame, year: int) -> pd.DataFrame:
    return d[d["date"].dt.year == year].reset_index(drop=True)


def _pack(frames: list, p: Path, got: str) -> dict:
    return {"frames": frames, "files": [(str(p.relative_to(spec.REPO)) if p.is_relative_to(spec.REPO) else str(p), got)]}


def new_full(variant: str) -> dict:
    """Новые итоговые версии full: h1 `H1-N.OBA.P`; h5 и h22 — ряды ворот `nh/sloj` (потеря — по столбцу F; h5 — три зерна; h22 — k1 ложь / истина)."""
    if variant == "h1":
        p = spec.NH / "h1/H1-N.OBA.P.series.parquet"
        d, got = read(p, ["date", "ticker", "rv", "f", "tp"])
        return _pack([readers.clip(d)], p, got)
    h = 5 if variant == "h5" else 22
    p = spec.NH / f"sloj/H{h}-NHS.DS.full.series.parquet"
    d, got = read(p, ["date", "ticker", "rv", "tp", "F", "seed_i", "k1"])
    d = readers.clip(d[d["k1"] == (variant == "h22k")])
    seeds = sorted(d["seed_i"].unique())
    if len(seeds) != (3 if h == 5 else 1):
        raise SravError(f"{p.name}: зёрен {len(seeds)}")
    return _pack([d[d["seed_i"] == s].drop(columns=["seed_i", "k1"]).rename(columns={"F": "f"}).reset_index(drop=True)
                  for s in seeds], p, got)


def new_t19(variant: str) -> dict:
    """Тест 2019 (строки 2019 года): h5 `N+O` (столбец G по зёрнам), h22 `P` (столбец f; с сигналом — f_k1)."""
    if variant == "h5":
        p = spec.NH / "t19e/T19E_N+O.parquet"
        d, got = read(p, ["date", "ticker", "rv", "tp", "G", "seed"])
        d = only_year(d, 2019)
        return _pack([g.drop(columns="seed").rename(columns={"G": "f"}).reset_index(drop=True) for _, g in d.groupby("seed", sort=True)], p, got)
    p = spec.NH / "h22/H22-NH.P.t19.series.parquet"
    col = "f_k1" if variant == "h22k" else "f"
    d, got = read(p, ["date", "ticker", "rv", "tp", col])
    return _pack([only_year(d, 2019).rename(columns={col: "f"}) if col != "f" else only_year(d, 2019)], p, got)


def h1_t19() -> dict:
    """Ряд h1 теста 2019 из листа В33-RYADY: `nh/ryady/*T2019*h1*.parquet` (без файлов потерь и зёрен), столбец `versiya`: PO | P. Нет файла — пустой словарь."""
    out = {}
    for p in sorted(spec.RYADY.glob("*T2019*h1*.parquet")) if spec.RYADY.is_dir() else []:
        if any(w in p.name.upper() for w in ("POTERI", "ZERNA")):
            continue
        d, got = read(p, ["date", "ticker", "rv", "f", "versiya"] + (["tp"] if "tp" in pq.read_schema(p).names else []))
        for v, g in d.groupby("versiya"):
            key = H1_KEYS.get(v)
            if key is None:
                raise SravError(f"{p.name}: неизвестное значение versiya {v!r}; ждали {sorted(H1_KEYS)}")
            out[key] = _pack([only_year(g.drop(columns="versiya"), 2019)], p, got)
    return out


def old_full(variant: str) -> dict:
    """Прежние итоговые версии full: путь и sha — из `itog/VERSII.csv` (sha — до чтения)."""
    vid = spec.OLD_ID[variant]
    rel, sha = bylo.versii()[vid]
    p = spec.REPO / rel
    if variant == "h5":
        d, got = read(p, ["date", "ticker", "rv", *SEEDS], sha)
        return _pack([readers.clip(d[["date", "ticker", "rv"]].assign(f=d[c].to_numpy(float))) for c in SEEDS], p, got)
    d, got = read(p, ["date", "ticker", "rv", "f"], sha)
    return _pack([readers.clip(d)], p, got)


def harj(h: int, t19: bool = False) -> dict:
    """Новая HAR-J K14.W62: sha — из записки HAR-J до чтения; full — годы 2017–2025, тест 2019 — строки 2019 года (роль `test2019`)."""
    name = f"{bylo.HJ_PREFIX}_{'T2019_' if t19 else ''}h{h}.parquet"
    p = bylo.RYADY / name
    d, got = read(p, ["date", "ticker", "rv", "f", "tp"], bylo.zapiska_sha()[name])
    return {"frames": [only_year(d, 2019) if t19 else readers.clip(d)], "files": [(str(p), got)]}
