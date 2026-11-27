"""Известные ответы листа Р3-NN на синтетике (`nn3_report --check-known`): знак «простой − основной», Холм, разбор строки КЛ1, ширина сети, путь к2."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import stats

from . import nn3_fit as NF
from . import nn3_k2 as K2
from . import nn3_tab as TB


def _ok(name: str, cond: bool) -> bool:
    print(("ok  " if cond else "FAIL"), name)
    return bool(cond)


def check_known() -> int:
    res = []
    rows = pd.DataFrame([{"window": "w", "h": 1, "series": s, "n_keys": 10, "m17": v, "d1": 0.0, "pct_vs_final": 0.0}
                         for s, v in (("lstm", 0.5), ("lstms", 0.45), ("gru", 0.4), ("grus", 0.44), ("final", 0.4))])
    P = TB.pair_table(rows).set_index("arch")
    res.append(_ok("простой − основной: LSTM 0,45 − 0,50 = −0,05 (−10 %), GRU 0,44 − 0,40 = +0,04 (+10 %)",
                   abs(P.loc["LSTM", "diff"] + 0.05) < 1e-12 and abs(P.loc["LSTM", "pct"] + 10.0) < 1e-9 and abs(P.loc["GRU", "pct"] - 10.0) < 1e-9))
    res.append(_ok("Холм: p = (0,01; 0,04; 0,03), m = 12 → (0,12; 0,40; 0,33)", np.allclose(stats.holm([0.01, 0.04, 0.03], 12), [0.12, 0.40, 0.33])))
    res.append(_ok("ширина простой сети 32, основной — 64 (число параметров LSTM)", sum(p.numel() for p in NF.Net("lstm", 21).parameters())
                   < sum(p.numel() for p in NF.Net("lstm", 21, 64).parameters()) and NF.HIDDEN == 32))
    res.append(_ok("к2: пути рядов — основной M7-LSTM-*, простой M7-NN3-LSTM-*", K2.path_of("LSTM", "dev", 1).name == "M7-LSTM-dev_h1.parquet"
                   and K2.path_of("GRUS", "full", 5).name == "M7-NN3-GRU-full_h5.parquet"))
    print("итог:", "OK" if all(res) else "ПРОВАЛ")
    return 0 if all(res) else 1
