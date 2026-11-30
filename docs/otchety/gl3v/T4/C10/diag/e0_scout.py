"""C10 диагностики (arhitektor, лист Р7-ARH10): разведка входов — столбцы, ключи, сторож dev. Только чтение, вывод в stdout."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
END = pd.Timestamp("2021-12-31")


def main():
    for h in (1, 5, 22):
        d = pd.read_parquet(ROOT / f"data/regen/gl3v/KAL/KAL.HARJ.KL1.dev.h{h}.parquet")
        print("KAL HARJ KL1 h", h, list(d.columns), len(d), d["date"].max())
    for f in ("C1_m10_tables.r2.parquet",):
        t = pd.read_parquet(ROOT / "data/regen/gl3v/T4" / f)
        print(f, t.shape, list(t.columns)[:60], pd.to_datetime(t["date"]).min(), pd.to_datetime(t["date"]).max())
    for nm in ("T4C8H1.unit_h1_O.pkl", "T4C8H5.unit_h5_O.pkl", "T4C8H22.unit_h22_O.pkl", "T4C9H22.unit_h22_O.pkl"):
        p = ROOT / "data/regen/gl3v/T4" / nm
        if not p.exists():
            print("нет", nm)
            continue
        u = pickle.load(open(p, "rb"))
        u = u.get("u", u)
        k = u["key"]
        print(nm, list(u.keys())[:20], list(k.columns), len(k), pd.to_datetime(k["tp"]).max())
        print("  series:", list(u["series"].keys())[:30], "| cores:", list(u.get("cores", {}).keys())[:20] if isinstance(u.get("cores"), dict) else type(u.get("cores")))
        print("  date min", pd.to_datetime(k["date"]).min())
        if pd.to_datetime(k["tp"]).max() > END:
            raise SystemExit("выход за dev")
    for h in (1, 5, 22):
        m = json.loads((ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text())
        for v in m["versions"]:
            devs = [s for s in v["series"] if ".dev." in s or "dev" in s.split("/")[-1]]
            print("FIX h", h, v["model"], v["series_id"], v["role"], v.get("kl"), v["numbers"].get("m17_dev"), devs[:3])
    try:
        import lightgbm
        print("lightgbm", lightgbm.__version__)
    except Exception as e:  # noqa: BLE001
        print("lightgbm нет", e)
    print("OK e0")


if __name__ == "__main__":
    sys.exit(main())
