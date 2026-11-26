"""Ряды прогнозов и метаданные T2: data/regen/gl3v/T2/<id>_h<h>_s<seed>.parquet и мета-JSON; чтение для правила выбора."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from models_v2.gl3v.t2 import steps
from models_v2.gl3v.t2.spec import SEEDS

OUT = steps.OUT


def path(id_: str, h: int, seed: int) -> Path:
    return OUT / f"{id_}_h{h}_s{seed}.parquet"


def meta_path(id_: str, h: int) -> Path:
    return OUT / f"{id_}_h{h}_meta.json"


def exists(id_: str, h: int, seeds=SEEDS) -> bool:
    return all(path(id_, h, s).exists() for s in seeds)


def save(id_: str, h: int, seed: int, df: pd.DataFrame, sha: str, spec_d: dict, secs: float, hps: dict | None = None) -> None:
    """Атомарная запись ряда и обновление меты (best_iteration по шагам, sha кода, версии, потоки, секунды)."""
    import xgboost
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path(id_, h, seed).with_suffix(".tmp")
    df.to_parquet(tmp)
    os.replace(tmp, path(id_, h, seed))
    mp = meta_path(id_, h)
    meta = json.loads(mp.read_text()) if mp.exists() else {"id": id_, "h": h, "seeds": {}}
    meta.update({"code_sha": sha, "spec": spec_d, "xgboost": xgboost.__version__, "nthread": 1})
    meta["seeds"][str(seed)] = {"secs": round(secs, 1), "trees": {str(int(k)): int(v) for k, v in
                                df.groupby("step")["trees"].first().items()}}
    if hps:
        meta["seeds"][str(seed)]["hp"] = {str(k): v for k, v in hps.items()}
    mp.write_text(json.dumps(meta, indent=1, sort_keys=True))


def load(id_: str, h: int, seed: int, keys: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ряд (date, ticker, rv, f, step, trees); keys — кадр (date, ticker) строк dev для ограничения (X0 хранит и цели 2021 из full)."""
    df = pd.read_parquet(path(id_, h, seed))
    df["date"] = pd.to_datetime(df["date"])
    if keys is not None:
        df = keys.merge(df, on=["date", "ticker"], how="left", validate="one_to_one")
        if df["F"].isna().any():
            raise ValueError(f"{id_} h={h} s={seed}: не хватает {int(df['F'].isna().sum())} строк dev")
    return df.rename(columns={"y": "rv", "F": "f"})
