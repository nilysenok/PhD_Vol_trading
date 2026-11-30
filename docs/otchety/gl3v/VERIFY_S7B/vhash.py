"""VERIFY_S7B: sha256 рядов авторов (для раздела «CSV-строки») и моих рядов. Для трёх зёрен — sha256 конкатенации байтов файлов в порядке зёрен 42, 43, 44. Запуск: python3 -W ignore vhash.py -> hash_s7b.csv"""
import hashlib
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RG = ROOT / "data/regen/gl3v"


def sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


R = RG
items = {
    "XGB h1 S1 dev (T2S5.S1, зерно 42)": [R / "T2/T2S5.S1_h1_dev_s42.parquet"],
    "XGB h1 S1 full 2022–2025 (T2S5.S1, зерно 42)": [R / "T2/T2S5.S1_h1_add_s42.parquet"],
    "XGB h5 K2 dev (T2S5.K2, зёрна 42–44)": [R / f"T2/T2S5.K2_h5_dev_s{s}.parquet" for s in (42, 43, 44)],
    "XGB h5 K2 full 2022–2025 (T2S5.K2, зёрна 42–44)": [R / f"T2/T2S5.K2_h5_add_s{s}.parquet" for s in (42, 43, 44)],
    "LightGBM h5 S1 dev (T3S4.h5.S1, зерно 42)": [R / "T3/T3S4.h5.S1.h5.s42.parquet"],
    "LightGBM h5 S1 full 2022–2025 (T3S4.h5.S1, зерно 42)": [R / "T3/T3S4.h5.S1.full.h5.s42.parquet"],
    "HAR-J h5 Z.E2P6 КЛ1 dev (T1S7)": [R / "T1/T1S7.h5.Z.E2P6.KL1.dev.parquet"],
    "HAR-J h5 Z.E2P6 КЛ1 full (T1S7)": [R / "T1/T1S7.h5.Z.E2P6.KL1.full.parquet"],
    "HAR-J h5 Z.E2P6 КЛ0 dev (T1S7)": [R / "T1/T1S7.h5.Z.E2P6.KL0.dev.parquet"],
    "HAR-J h5 P6 КЛ1 full (T1S7)": [R / "T1/T1S7.h5.P6.KL1.full.parquet"],
    "HAR-J h5 E2 КЛ1 full (T1S7)": [R / "T1/T1S7.h5.E2.KL1.full.parquet"],
    "decision.json (T1/S7)": [ROOT / "docs/otchety/gl3v/T1/S7/decision.json"],
    "decisions_h1.json (T2/S5)": [ROOT / "docs/otchety/gl3v/T2/S5/decisions_h1.json"],
    "decisions_h5.json (T2/S5)": [ROOT / "docs/otchety/gl3v/T2/S5/decisions_h5.json"],
    "decisions.json (T3/S4)": [ROOT / "docs/otchety/gl3v/T3/S4/decisions.json"],
}
rows = [{"объект": k, "sha256": sha(v), "файлов": len(v)} for k, v in items.items()]
pd.DataFrame(rows).to_csv(HERE / "hash_s7b.csv", index=False)
for r in rows:
    print(r["sha256"], r["файлов"], r["объект"])
