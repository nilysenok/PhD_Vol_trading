"""VERIFY_R7D: проверка гипотезы — на своих ключах ряда HAR-J h=1 (не общих) разбивка В9 другая? Запуск: python3 -W ignore b9_ownkeys.py"""
import sys
from pathlib import Path

import numpy as np

sys.argv = sys.argv[:1]
import b9_u3 as B  # noqa: E402

own = B.frames[1]["HAR-J"]
dts, m = B.v9_market(own)
lab = B.pd.Series(B.v9_labels(m), index=dts)
com = B.C.common_keys(list(B.frames[1].values()))
f = B.C.restrict(own, com)
lb = f.date.map(lab).fillna(-1).astype(int)
print("строк на общих ключах при метках со своих ключей:", {k: int((lb == k).sum()) for k in (0, 1, 2, -1)})
print("строк в блоке В9 h=1: низкий 12218, средний 9739, высокий 13279, не определён 4000; строк своего ряда:", len(own), "общих:", len(f))
