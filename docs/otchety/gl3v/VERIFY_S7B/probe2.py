"""Проба рядов автора h5 (служебный файл проверяющего)."""
import json

import pandas as pd

from vxlib import *  # noqa: F401,F403

for f in ["U/T2S2/D1_h5_s42.parquet", "T2/T2S5.K2_h5_dev_s42.parquet", "T2/T2S5.K2_h5_add_s42.parquet"]:
    d = pd.read_parquet(RG / f)
    print(f, d.shape, list(d.columns), pd.to_datetime(d["date"]).min(), pd.to_datetime(d["date"]).max())
print(json.dumps(json.load(open(RG / "U/T2S2/D1_h5.json")))[:900])
cx = make_ctx(5)
print(cx.X.shape, [c for c in HARJ_D0 if c not in cx.cols])
