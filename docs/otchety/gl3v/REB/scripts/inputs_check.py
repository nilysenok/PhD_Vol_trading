"""REB G2: sha256 всех 108 входов снимка и манифестов; max date / t⁺ прочитанных рядов < 2026-03-02."""
import glob
import json
import os
import sys

import pandas as pd

import reb_lib as L


def main():
    snap = L.snapshot()
    bad = []
    n = 0
    mx = pd.Timestamp("1900-01-01")
    for rel, sha in snap["inputs"].items():
        p = L.ROOT + rel
        n += 1
        if not os.path.exists(p):
            bad.append((rel, "нет файла"))
            continue
        if L.sha256_file(p) != sha:
            bad.append((rel, "sha не совпал"))
            continue
        if rel.endswith(".parquet"):
            df = pd.read_parquet(p)
            for c in ("date", "t_plus"):
                if c in df.columns:
                    v = pd.to_datetime(df[c]).max()
                    # столбцы t_plus допускаются до конца окна выпуска; запрет — на даты >= LIMIT
                    mx = max(mx, v)
                    if v >= L.LIMIT:
                        bad.append((rel, "%s max %s >= %s" % (c, v.date(), L.LIMIT.date())))
    manifests = sorted(glob.glob(L.GL + "FIX/FIX_h*.json"))
    for m in manifests:
        json.load(open(m, encoding="utf-8"))
    forb = [r for r in snap["inputs"] if "test_locked" in r or "data/fwd" in r or r.endswith(".env")]
    print("входов %d, sha совпали %d, нарушений %d; манифестов FIX %d; max дата %s; запрещённых путей %d"
          % (n, n - len(bad), len(bad), len(manifests), mx.date(), len(forb)))
    for b in bad:
        print(b)
    sys.exit(1 if bad or forb else 0)


if __name__ == "__main__":
    main()
