"""Снимок матрицы 234 признаков (23 собственных из features_all + 211 внешних из features_pit_v3) с целями, строки ≤ 31.12.2025.

Строки позже LAST_DATE не материализуются: фильтр при чтении parquet. Родные NaN остаются; ±inf → NaN. Цели — как в
`common/data.py`: y{h} = RV дня t+h в строках бумаги, tp{h} — его дата; последние h строк бумаги без цели.
CLI: `python3 -m models_v2.gl3v.xgbtik.snimok` — пишет снимок, SETKA.csv (если нет) и строки VHODY_SHA.csv.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from .consts import DIR, HORIZONS, LAST_DATE, MATRIX, ROOT, SETKA, VHODY
from .store import sha_file


def build_panel(own_path, pit_path, last: pd.Timestamp, cols: list, own_cols) -> pd.DataFrame:
    """Панель (date, ticker, cols..., y{h}, tp{h}); `own_cols` — какие из `cols` берутся из собственных признаков."""
    own_names = [c for c in cols if c in set(own_cols)]
    ext = [c for c in cols if c not in set(own_cols)]
    own = pd.read_parquet(own_path, columns=["date", "ticker"] + own_names, filters=[("date", "<=", last.date())])
    pit = pd.read_parquet(pit_path, columns=["date", "ticker"] + ext, filters=[("date", "<=", last)])
    own["date"], pit["date"] = pd.to_datetime(own["date"]), pd.to_datetime(pit["date"])
    df = own.merge(pit, on=["date", "ticker"], how="inner", validate="one_to_one")
    if len(df) != len(own):
        raise ValueError("собственные и внешние признаки не совпадают по ключам (date, ticker)")
    df = df[["date", "ticker"] + cols].sort_values(["ticker", "date"]).reset_index(drop=True)
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    by = df.groupby("ticker", sort=False)
    tg = {}
    for h in HORIZONS:
        tg[f"y{h}"] = by["rv"].shift(-h)
        tg[f"tp{h}"] = by["date"].shift(-h)
    df = pd.concat([df, pd.DataFrame(tg)], axis=1)
    if df["date"].max() > last:
        raise ValueError("в снимок попала дата после отсечки")
    return df


def append_vhody(rows: list, path: Path = VHODY) -> None:
    """Дописывает (имя, путь, sha256, байт, примечание); строка с тем же именем и sha не повторяется."""
    have = set()
    if path.exists():
        with open(path, newline="") as f:
            have = {(r["name"], r["sha256"]) for r in csv.DictReader(f)}
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["name", "path", "sha256", "bytes", "note"])
        for r in rows:
            if (r[0], r[2]) not in have:
                w.writerow(r)


def main() -> None:
    from models_v2.gl3v.common import data
    from . import grid
    cols = data.feature_cols()
    if not SETKA.exists():
        grid.write_setka()
    DIR.mkdir(parents=True, exist_ok=True)
    df = build_panel(data.FEATURES_DISS, data.FEATURES_PIT_V3, LAST_DATE, cols, data.OWN_FEATURES)
    df.to_parquet(MATRIX, index=False)
    srcs = [("features_all", data.FEATURES_DISS, "23 собственных признака"),
            ("features_pit_v3", data.FEATURES_PIT_V3, "211 внешних признаков (PIT, 135 пересчитаны)"),
            ("config_234", data.CONFIG, "список 234 признаков"),
            ("matrica_234", MATRIX, f"снимок: {len(df)} строк, даты {df['date'].min().date()}..{df['date'].max().date()}"),
            ("SETKA", SETKA, "8 точек LHS, зерно 2811")]
    append_vhody([(n, str(p.relative_to(ROOT)) if ROOT in p.parents else str(p), sha_file(Path(p).resolve()),
                   Path(p).resolve().stat().st_size, note) for n, p, note in srcs])
    print(len(df), df["date"].max().date(), sha_file(MATRIX))


if __name__ == "__main__":
    main()
