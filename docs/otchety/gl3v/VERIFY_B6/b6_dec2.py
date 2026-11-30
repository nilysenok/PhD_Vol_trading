"""VERIFY_B6: отклонённые и промежуточные ступени (D6, R2, G120 h1; D1, D3, S1 h22; G250 h5): (1) моё переобучение D6/R2/G120 против рядов авторов
(рядов с прежним code_sha D6 / до правки chain.py), (2) решение (42) своим кодом. Запуск: PYTHONPATH=<корень> python3 b6_dec2.py <scratch>"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
SP = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/VERIFY_R5S"))
import vboot as B  # noqa: E402
import vlib as V  # noqa: E402
import vsel as S  # noqa: E402

V.ROOT = str(ROOT) + "/"
V.RG = V.ROOT + "data/regen/gl3v/"
warnings.filterwarnings("ignore")
np.seterr(all="ignore")
RD = lambda p: pd.read_parquet(V.RG + p)  # noqa: E731
seeds = (42, 43, 44)

# (1) побитная сверка переобучения
rows = []
for k, nm in (("h1d6", "D6"), ("h1r2", "R2"), ("h1g120", "G120")):
    for s in seeds:
        a = RD(f"U/T2S3/{nm}_h1_dev_s{s}.parquet")
        m = a.merge(pd.read_parquet(SP / f"{k}_s{s}.parquet"), on=["date", "ticker"], suffixes=("_a", "_b"), validate="one_to_one")
        rows.append({"ступень": nm, "зерно": s, "строк_автор": len(a), "общих": len(m), "деревья_совпали": bool((m["trees_a"] == m["trees_b"]).all()),
                     "F_побитно_F32": bool((m["F_a"].astype("float32").to_numpy() == m["F_b"].astype("float32").to_numpy()).all()), "макс_отн_разн": float(np.abs(m["F_a"].astype(float) / m["F_b"].astype(float) - 1).max())})
pd.DataFrame(rows).to_csv(OUT / "cmp_h1_rejected.csv", index=False)
print(pd.DataFrame(rows).to_string())

# (2) решения (42)
fr = lambda df, h, rv, f: V.frame(df, h, rv=rv, f=f)  # noqa: E731
out = []


def decide(name, h, base_frames, cand_frames):
    sb, sc = S.select(base_frames, h), S.select(cand_frames, h)
    L = V.pair(S.final_frames(cand_frames, sc["pick"]), S.final_frames(base_frames, sb["pick"]), h, "dev")
    d = B.decision(L, h)
    r = {"ступень": name, "КЛ_база": sb["pick"], "КЛ_кандидат": sc["pick"], "М17_кандидат": V.m17(L, "a"), "М17_база": V.m17(L, "b"), "потеря_%": d["loss"], "верх_replica_%": d["up_replica"],
         "верх_own_B20000_%": d["up_own_big"], "(а)": d["loss"] <= 0.5, "(б)": d["up_own_big"] <= 1.0, "принята": bool(d["loss"] <= 0.5 and d["up_own_big"] <= 1.0)}
    out.append(r)
    print(r, flush=True)


b1 = [fr(RD(f"T2/T2-FULL_h1_s{s}.parquet"), 1, "y", "F") for s in seeds]
for nm in ("D6", "R2", "G120"):
    decide(f"T2S3.{nm}", 1, b1, [fr(RD(f"U/T2S3/{nm}_h1_dev_s{s}.parquet"), 1, "y", "F") for s in seeds])
decide("T2S3.S1 (dev-часть)", 1, b1, [fr(RD("U/T2S3/S1_h1_dev_s42.parquet"), 1, "y", "F")])
b22 = [fr(RD(f"U/T2S2/K3_h22_s{s}.parquet"), 22, "y", "F") for s in seeds]
for nm in ("D3", "D1"):
    decide(f"T2S4.{nm}", 22, b22, [fr(RD(f"U/T2S4/{nm}_h22_s{s}.parquet"), 22, "y", "F") for s in seeds])
decide("T2S4.S1", 22, b22, [fr(RD("U/T2S4/S1_h22_s42.parquet"), 22, "y", "F")])
b5 = [fr(RD(f"T3/T3S2.R2.h5.s{s}.parquet"), 5, "rv", "f") for s in seeds]
decide("T3S3.G250", 5, b5, [fr(RD(f"T3/T3S3.h5.G250.dev.s{s}.parquet"), 5, "rv", "f") for s in seeds])
decide("T3S3.S1 (dev)", 5, b5, [fr(RD("T3/T3S3.h5.S1.dev.s42.parquet"), 5, "rv", "f")])
pd.DataFrame(out).to_csv(OUT / "dec2_b6.csv", index=False)
# S1 = зерно 42 вложенной ступени побитно?
for a, b, nm in (("U/T2S3/G120_h1_dev_s42.parquet", "U/T2S3/S1_h1_dev_s42.parquet", "h1 G120 s42 = S1"), ("U/T2S4/D3_h22_s42.parquet", "U/T2S4/Kc_h22_s42.parquet", "h22 D3 s42 = Kc"),
                 ("T3/T3S2.R2.h5.s42.parquet", "T3/T3S3.h5.S1.dev.s42.parquet", "h5 R2 s42 = S1 (dev)"), ("U/T2S2/K3_h22_s42.parquet", "U/T2S4/S1_h22_s42.parquet", "h22 K3 s42 = S1")):
    x, y = RD(a), RD(b)
    ca, cb = ("F", "F") if "F" in x.columns else ("f", "f")
    ok = len(x) == len(y) and bool((x[ca].astype("float32").to_numpy() == y[cb].astype("float32").to_numpy()).all())
    print(nm, "побитно:", ok, len(x), len(y))
