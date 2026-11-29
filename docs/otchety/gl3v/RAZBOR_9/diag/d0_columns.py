"""RAZBOR_9 diag d0: печать столбцов и диапазона дат сохранённых рядов (только чтение).

Запуск: python3 -I docs/otchety/gl3v/RAZBOR_9/diag/d0_columns.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
FILES = [
    "data/regen/gl3v/T3/T3c2.F2.h1.s0.parquet",
    "data/regen/gl3v/T1/T1s4.Cjfe.KL0.dev.h5.parquet",
    "data/regen/gl3v/T1/T1s4.P1.KL0.dev.h5.parquet",
    "data/regen/gl3v/U/T2S2/K3_h22_s42.parquet",
    "data/regen/gl3v/T2/T2-FULL_h1_s42.parquet",
]


def main() -> int:
    for rel in FILES:
        p = ROOT / rel
        df = pd.read_parquet(p)
        dcol = next((c for c in df.columns if "date" in c.lower() or c == "d"), None)
        rng = (df[dcol].min(), df[dcol].max()) if dcol else ("?", "?")
        print(rel, len(df), list(df.columns), rng)
    return 0


if __name__ == "__main__":
    sys.exit(main())
