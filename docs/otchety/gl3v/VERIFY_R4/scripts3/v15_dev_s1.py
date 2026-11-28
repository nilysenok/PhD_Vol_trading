"""Р4-V3: dev-окно T1S.S1 h1: даты 2017–2021 без последней даты (цель t+ = 2022) против DM_TEKUSHCHIE (0.2844) и FINAL_ZH1 (1262 даты, 21454 строки)."""
import pandas as pd

import v3_core as C
import v8_dm as V

bb, bf = C.load_ver(C.ver(1, "T1S.S1", "KL1"))
fb = C.loss_frame(bb, bf)
hb, hf = V.hybrid(1)
fh = C.loss_frame(hb, hf)
dev = fb[(fb.date >= "2017-01-01") & (fb.date <= "2021-12-31")]
dates = sorted(dev.date.unique())
print("последние даты dev:", [str(x)[:10] for x in dates[-3:]], "n", len(dates))
x = dev[dev.date < dates[-1]]
y = fh[(fh.date >= "2017-01-01") & (fh.date < dates[-1])]
print("без последней даты: дат", x.date.nunique(), "строк", len(x), "М17 базы", round(C.m17(x), 6), "М17 гибрида (общие)", round(C.m17(C.restrict(y, C.common_keys([x, y]))), 6))
print("FINAL_ZH1 строка h1 HAR-J T1-FULL-FINAL: см. note в DM_TEKUSHCHIE: m17_hybrid 0.2809098846, m17_base 0.2843796248")
