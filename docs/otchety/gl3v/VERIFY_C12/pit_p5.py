import sys, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12")
import numpy as np, pandas as pd
import c12v_core as V
C9 = V.C9
C8 = C9.C8
G = V.ROOT / "data/regen/gl3v"
END = pd.Timestamp("2021-12-31")
for p in ("KAL/KAL.HARC.KL1.dev.h5.parquet", "KAL/KAL.HARC.KL1.full.h5.parquet", "T3/T3S2.R2.h5.s42.parquet", "T3/T3S2.R2.full.h5.s42.parquet"):
    d = pd.read_parquet(G / p, columns=["date", "ticker"] + (["tp"] if "KAL" in p else []))
    d["date"] = pd.to_datetime(d["date"])
    print(p, len(d), d.date.min().date(), d.date.max().date(), "строк date в (2021-12-23;2021-12-31]:", int(((d.date > "2021-12-23") & (d.date <= END)).sum()), "cols", list(d.columns))
# проверка: P5½ последних 4 дат dev из full-ряда C8 = моя сборка из KAL full и R2 (dev+add) c КЛ1 по закрытым парам (tp <= d, свой код)
full = pd.read_parquet(V.T4 / "T4C8H5.F.full_h5.parquet")
full["date"] = pd.to_datetime(full["date"])
print("full C8 h5 cols", list(full.columns), len(full))
tail = full[(full.date > "2021-12-23") & (full.date <= END)]
print("строк ряда full C8 h5 на датах 2021-12-24..31:", len(tail), "даты", sorted(tail.date.dt.date.unique()))
f0 = C8.kal_lnf("KAL/KAL.HARC.KL1.full.h5.parquet")
r2 = C8.raw_lnf([[f"T3/T3S2.R2.h5.s{s}.parquet", f"T3/T3S2.R2.full.h5.s{s}.parquet"] for s in (42, 43, 44)], 5, kl=True)
m = tail[["date", "ticker", "lnf"]].merge(f0[["date", "ticker", "lnf"]].rename(columns={"lnf": "f0"}), on=["date", "ticker"], how="left").merge(r2[["date", "ticker", "lnf"]].rename(columns={"lnf": "r2"}), on=["date", "ticker"], how="left")
print("NaN f0/r2 на хвосте:", int(m.f0.isna().sum()), int(m.r2.isna().sum()))
print("P5½ хвоста full = ½(F⁰+L[R2]) моя сборка: max|Δ|", float(np.abs(m.lnf - 0.5 * (m.f0 + m.r2)).max()))
# PIT КЛ1: на дату d при расчёте КЛ1 участвуют пары tp <= d; для d <= 2021-12-31 это пары с tp <= 2021-12-31 (без 2022)
P = C8.panel_h(5)
print("пар с tp <= 2021-12-31 к хвостовым датам: tp макс по паре строки хвоста", P[(P.date > "2021-12-23") & (P.date <= END)].tp.min().date(), "…", P[(P.date > "2021-12-23") & (P.date <= END)].tp.max().date(), "(t⁺ хвостовых строк в 2022; в КЛ1 дня d не входят: tp > d)")
# склейка: в ряде full C8 h5 при тех же датах нет ли зависимости от 2022: сверка по файлам, где строки date<=2021-12-23 есть и в dev и в full (КЛ1 по dev vs full) - побитно
ud = V.load_unit("T4C8H5.unit_h5_O.pkl")
kd = C9.key_of(ud)
a = full.merge(kd[["date", "ticker"]].assign(u=np.asarray(ud["series"]["F"], float)), on=["date", "ticker"], how="inner")
print("общие строки unit dev C8 h5 и full C8 h5:", len(a), "побитно:", bool(np.array_equal(C9.bits(a.lnf.to_numpy()), C9.bits(a.u.to_numpy()))))
