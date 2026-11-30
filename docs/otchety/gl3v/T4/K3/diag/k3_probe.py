"""K3 (arhitektor, Р8-K3): проба состава файлов — столбцы и диапазон дат. Без y-оценок, только структура.

Сторож: ни один читаемый файл не должен содержать дат ≥ 2026-03-02 (иначе отказ до печати).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
LOCK = pd.Timestamp("2026-03-02")
T3 = ROOT / "data/regen/gl3v/T3"
T4 = ROOT / "data/regen/gl3v/T4"
FILES = [T3 / "T3c3.F3.h22.s0.parquet", T3 / "T3c3.F3.full.h22.s0.parquet", T3 / "T3c11.M22.h22.s42.parquet",
         T4 / "T4C9H22.F.full_h22.parquet", T4 / "T4C8H22.F.full_h22.parquet", T4 / "T4C8H5.F.full_h5.parquet"]


def guard(df, name):
    for c in ("date", "tp", "tp22", "tp5", "t_plus"):
        if c in df:
            m = pd.to_datetime(df[c]).max()
            if m >= LOCK:
                raise SystemExit(f"сторож: {name} {c} {m.date()} ≥ {LOCK.date()}")


for f in FILES:
    d = pd.read_parquet(f)
    guard(d, f.name)
    print(f.name, len(d), list(d.columns)[:14], pd.to_datetime(d["date"]).min().date(), pd.to_datetime(d["date"]).max().date())
for s in (42, 43, 44):  # известный ответ для листа K3-0: dev-часть full-прогона = dev-ряд побитно (те же шаги 2017–2021)
    a = pd.read_parquet(T3 / f"T3c3.NOES.h22.s{s}.parquet")
    b = pd.read_parquet(T3 / f"T3c3.NOES.full.h22.s{s}.parquet")
    guard(b, "NOES.full")
    m = a.merge(b, on=["date", "ticker"], how="left", suffixes=("", "_f"))
    print(f"NOES s{s}: dev {len(a)}, full {len(b)}, строк dev без пары в full {int(m['f_f'].isna().sum())}, "
          f"max|f_dev − f_full| {float((m['f'] - m['f_f']).abs().max())}")
p = pd.read_parquet(ROOT / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"])
p["date"] = pd.to_datetime(p["date"])
p = p[p["date"] < LOCK]
print("панель: min", p["date"].min().date(), "max", p["date"].max().date())
print(p.groupby("ticker")["date"].min().dt.date.value_counts().sort_index().to_string())
