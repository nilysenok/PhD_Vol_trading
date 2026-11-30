"""VERIFY_C12 п. 8: full-ряды автора против моих. (1) dev-часть full-файлов = мой dev-ряд побитно (h1 HGT, C1k; h5 F5s; h22 HS22s, HS22ss из pkl).
(2) h1 full HGT пересчитан моим кодом на full-кадре (walk по 2017-2025) — побитно с файлом автора. Ничего не пишет."""
import sys, pickle, time
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12")
import numpy as np, pandas as pd
import c12v_core as V
C, C9 = V.C, V.C9
SC = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12/"
T4 = V.T4


def rd(n):
    d = pd.read_parquet(T4 / n)
    d["date"] = pd.to_datetime(d["date"])
    return d


def bits(x):
    return np.ascontiguousarray(np.asarray(x, float)).view(np.int64)


mine = pickle.load(open(SC + "h1_mine.pkl", "rb"))
k = mine["key"][["date", "ticker"]].copy()
for nm, fn in (("HGT", "T4C12H1.F.full_h1.parquet"), ("C1k", "T4C12H1.C1k.full_h1.parquet")):
    f = rd(fn)
    m = k.assign(v=mine["mine"][nm]).merge(f[["date", "ticker", "lnf"]], on=["date", "ticker"], how="left")
    ok = m.lnf.notna()
    print(f"h1 {nm}: строк dev {len(m)}, найдено в full-файле {int(ok.sum())}, побитно {bool(np.array_equal(bits(m.v[ok]), bits(m.lnf[ok])))}")
# h5, h22: dev-ряды автора (unit) против full-файла (мои dev-ряды h5/h22 уже побитно = unit, см. stat_h5_22)
for unit, fn, col in (("T4C12H5.unit_h5_O.pkl", "T4C12H5.F5s.full_h5.parquet", "F5s"), ("T4C12H22.unit_h22_O.pkl", "T4C12H22.HS22s.full_h22.parquet", "HS22s"), ("T4C12H22.unit_h22_O.pkl", "T4C12H22.HS22ss.full_h22.parquet", "HS22ss")):
    u = V.load_unit(unit)
    key = C9.key_of(u)
    ser = np.asarray(u["series"][col], float)
    f = rd(fn)
    m = key[["date", "ticker"]].assign(v=ser).merge(f[["date", "ticker", "lnf"]], on=["date", "ticker"], how="left")
    ok = m.lnf.notna()
    print(f"{col}: строк dev {len(m)}, в full-файле {int(ok.sum())}, побитно {bool(np.array_equal(bits(m.v[ok]), bits(m.lnf[ok])))}")
# полный full-расчёт h1 HGT своим кодом
t0 = time.time()
fr = V.frame1_full() if hasattr(V, "frame1_full") else None
if fr is None:
    print("нет frame1_full в c12v_core: полный пересчёт h1 full не выполнен")
else:
    X = np.column_stack([fr["x13"], fr["l5"]])
    f, _ = V.run_walk(fr, X)
    a = rd("T4C12H1.F.full_h1.parquet")
    m = fr["key"][["date", "ticker"]].assign(v=f).merge(a[["date", "ticker", "lnf"]], on=["date", "ticker"], how="left")
    ok = m.lnf.notna()
    print(f"h1 full HGT: строк {len(m)}, в файле автора {int(ok.sum())}, побитно {bool(np.array_equal(bits(m.v[ok]), bits(m.lnf[ok])))}, max|Δ| {float(np.nanmax(np.abs(m.v[ok] - m.lnf[ok]))):.3e}; {time.time()-t0:.0f} с")
