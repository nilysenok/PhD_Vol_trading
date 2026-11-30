"""VERIFY_B6 (Р7-VB6b): все ряды T2S3 и T2S4, которые есть в реестре с прежним `code_sha`, — моё переобучение (в память) побитно с рядами авторов.
Зачем: правка `chain.py` после регистрации (T2S3 — дважды: после D6 и после всех ступеней; T2S4 — один раз) не должна менять ряды. D6 считан авторами кодом до первой правки, остальные — до второй;
если мои ряды, построенные из спецификации без `chain.py`, равны рядам всех ступеней побитно, правка рядов не затрагивала.
Ступени: T2S3 — D6, R2, G120 (зёрна 42–44, dev 2017–2021); T2S4 — D3, D1 (зёрна 42–44, 2017–2025), S1 (глубина 6, зерно 42), Kc/S1 h1 — в `b6b_cmp.py`.
Мой код — `b6_xgb.run` (в памяти, n_jobs 2); конфигурации D1, S1 h22 добавлены здесь словарём (модуль авторов не импортируется). Запуск: PYTHONPATH=<корень> python3 -W ignore b6b_cmp_t2.py → cmp_t2_b6b.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(ROOT))
import b6_xgb as BX  # noqa: E402

RG = ROOT / "data/regen/gl3v/U"
BX.CFG["h22d1"] = (22, 1, 51, 2, True, ["rv_m0"], range(2017, 2026))  # T2S4.D1: пни, глубина 1
BX.CFG["h22s1"] = (22, 6, 51, 2, True, ["rv_m0"], range(2017, 2026))  # T2S4.S1: глубина 6 (= K3), одно зерно
rows = []
for label, kind, seeds, path in (("T2S3.D6", "h1d6", (42, 43, 44), "T2S3/D6_h1_dev_s{s}.parquet"), ("T2S3.R2", "h1r2", (42, 43, 44), "T2S3/R2_h1_dev_s{s}.parquet"), ("T2S3.G120", "h1g120", (42, 43, 44), "T2S3/G120_h1_dev_s{s}.parquet"),
                                 ("T2S4.D3", "h22kc", (42, 43, 44), "T2S4/D3_h22_s{s}.parquet"), ("T2S4.D1", "h22d1", (42, 43, 44), "T2S4/D1_h22_s{s}.parquet"), ("T2S4.S1", "h22s1", (42,), "T2S4/S1_h22_s{s}.parquet")):
    for s in seeds:
        t0 = time.perf_counter()
        df, log, _ = BX.run(kind, 2, s)
        au = pd.read_parquet(RG / path.format(s=s))
        au = au[(au["date"].dt.year >= 2017) & (au["date"].dt.year <= 2025)]
        m = au.merge(df, on=["date", "ticker"], suffixes=("_a", "_b"), validate="one_to_one")
        a32, b32 = m["F_a"].astype("float32").to_numpy(), m["F_b"].astype("float32").to_numpy()
        r = {"ступень": label, "зерно": s, "строк_автор": len(au), "строк_моё": len(df), "общих": len(m), "полнота": len(au) == len(df) == len(m), "побитно_F32": bool((a32 == b32).all()),
             "макс_отн_разн": float(np.abs(m["F_a"].astype(float) / m["F_b"].astype(float) - 1).max()), "деревья_равны": bool((m["trees_a"] == m["trees_b"]).all()), "сек": round(time.perf_counter() - t0, 1)}
        rows.append(r)
        print(r, flush=True)
d = pd.DataFrame(rows)
d.to_csv(OUT / "cmp_t2_b6b.csv", index=False)
print(d.to_string(index=False))
print("побитно:", int(d["побитно_F32"].sum()), "из", len(d))
