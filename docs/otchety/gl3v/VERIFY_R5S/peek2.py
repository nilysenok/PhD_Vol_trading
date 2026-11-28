"""Разведка: F0 против F в рядах T2S2, пересечения ключей, границы дат."""
import glob
import json
import pandas as pd

R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/"
for p in sorted(glob.glob(R + "U/T2S2/*_s42.parquet")) + [R + "U/T2U.Kv.r2_h5_s42.parquet", R + "U/T2U.Kv_h22_s42.parquet"]:
    try:
        d = pd.read_parquet(p)
    except Exception as e:  # noqa: BLE001
        print(p, "нет", e)
        continue
    same = float((d["F0"] - d["F"]).abs().max()) if "F0" in d else None
    print(p.split("/")[-1], d.shape, list(d.columns)[:9], "maxdiff F0-F", same, str(d["date"].max())[:10])
print(json.dumps(json.load(open(R + "U/T2S2/D1_h5.json")), indent=0)[:1500])
