"""H22B: входы только dev. Внешний корень читается ТОЛЬКО на чтение, с фильтром date ≤ 2021-12-31 (строки позже в память не попадают).

Срезы кладутся в `data/regen/gl3v_lgbm/h22b/_in/`; `use()` направляет закрытый `common/data.py` на них (атрибуты модуля, код не правится).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from models_v2.gl3v.common import data

ROOT = Path(__file__).resolve().parents[3]
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
OUT = ROOT / "data/regen/gl3v_lgbm/h22b"
INP = OUT / "_in"
CUT = pd.Timestamp("2021-12-31")
SRC = {"features_all.parquet": "moex_volatility/data/features/features_all.parquet",
       "features_pit_v3.parquet": "data/regen/features_pit_v3.parquet"}


def make(data_root: Path = EXT) -> dict:
    """Срезы dev из внешнего корня (если ещё нет). Возвращает {имя: (строк, max date)}."""
    INP.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, rel in SRC.items():
        dst = INP / name
        if not dst.exists():
            t = ds.dataset(Path(data_root) / rel).to_table(filter=ds.field("date") <= CUT.to_pydatetime())
            tmp = dst.with_suffix(".tmp")
            pq.write_table(t, tmp)
            tmp.rename(dst)
        d = pd.to_datetime(pq.read_table(dst, columns=["date"]).to_pandas()["date"])
        if d.max() > CUT:
            raise SystemExit(f"отказ: в срезе {name} дата {d.max().date()} > 2021-12-31")
        info[name] = (len(d), str(d.max().date()))
    return info


def use() -> None:
    """Направить `common.data` на срезы dev; без срезов — отказ (внешний корень напрямую не читается)."""
    for name in SRC:
        if not (INP / name).exists():
            raise SystemExit(f"нет среза {name}: сначала `run --inputs`")
    data.FEATURES_DISS = INP / "features_all.parquet"
    data.FEATURES_PIT_V3 = INP / "features_pit_v3.parquet"
