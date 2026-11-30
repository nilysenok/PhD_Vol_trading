import sys, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12")
import numpy as np, pandas as pd
import c12v_core as V
C, C9 = V.C, V.C9
fr = V.frame1()
tk, d, tp, y = fr["tk"], fr["d"], fr["tp"], fr["y"]
X = np.column_stack([fr["x13"], fr["l5"]])
base, _ = V.run_walk(fr, X)
print("HGT база М17", C.m17q(y, base, tk))
# 1. замена целей с t+ >= 2020-01-01 шумом: ряд на датах < 2021 не должен меняться
rng = np.random.default_rng(7)
y2 = y.copy()
mask = tp >= np.datetime64("2020-01-01")
y2[mask] = np.exp(rng.normal(np.log(y[mask]).mean(), 1.0, mask.sum()))
fr2 = dict(fr)
fr2["y"] = y2
f2, _ = V.run_walk(fr2, X)
yrs = pd.DatetimeIndex(d).year.to_numpy()
for Y in range(2017, 2022):
    r = yrs == Y
    print(f"год {Y}: строк {r.sum()}; различных после замены целей t+>=2020: {int((f2[r] != base[r]).sum())}")
# 2. мутант «пул закрыт + 7 дней» должен быть виден тем же тестом
orig = C.closed
C.closed = lambda tp_, D: np.flatnonzero(tp_ < D + np.timedelta64(7, "D"))
fm, _ = V.run_walk(fr, X)
fm2, _ = V.run_walk(fr2, X)
C.closed = orig
print("мутант +7 дней: М17", C.m17q(y, fm, tk), "; различных в датах < 2020 (при замене целей):", int((fm2[yrs < 2020] != fm[yrs < 2020]).sum()), "; год 2020:", int((fm2[yrs == 2020] != fm[yrs == 2020]).sum()))
# 3. эмбарго
for e in (0, 1, 5):
    fe, _ = C.walk_g(fr, fr["b0"], X, "gbm", embargo=e, params=dict(V.LGB))
    print(f"эмбарго {e}: различных строк против эмбарго 1: {int((fe != base).sum())}; М17 {C.m17q(y, fe, tk):.10f}")
# 4. мутант М1: P5½ по t+ вместо даты выпуска -> утечка
u = V.load_unit("T4C8H5.unit_h5_O.pkl")
k5 = C9.key_of(u)
ser = np.asarray(u["series"]["F"], float)
kk = fr["key"]
o = pd.DataFrame({"date": k5["date"], "ticker": k5["ticker"], "v": ser})
m = kk[["tp", "ticker"]].rename(columns={"tp": "date"}).merge(o, on=["date", "ticker"], how="left")
v = m["v"].to_numpy(float)
print("М1 (P5½ на t+): NaN", int(np.isnan(v).sum()), "из", len(v))
l5m = np.where(np.isnan(v), fr["l5"], v - fr["b0"])
fl, _ = V.run_walk(fr, np.column_stack([fr["x13"], l5m]))
print("мутант М1 М17", C.m17q(y, fl, tk), " (честный", C.m17q(y, base, tk), ")")
# 5. мутант M2: l5 без вычитания (уровень ln P5½) и к ln HG
for nm, l in (("ln P5 без вычитания", fr["p5"]), ("к ln HG", fr["p5"] - V.load_unit("T4C10H1.unit_h1_O.pkl")["series"]["F"])):
    fx, _ = V.run_walk(fr, np.column_stack([fr["x13"], l]))
    print("M2", nm, "М17", C.m17q(y, fx, tk))
# 6. ffill/0 на хвосте (М4)
l0 = fr["l5"].copy()
miss = np.zeros(len(l0), bool)
dd = pd.DatetimeIndex(d)
miss[(dd > "2021-12-23")] = True
print("строк хвоста (date > 2021-12-23):", int(miss.sum()))
l0z = l0.copy(); l0z[miss] = 0.0
fz, _ = V.run_walk(fr, np.column_stack([fr["x13"], l0z]))
print("М4 (0 на хвосте): различных строк", int((fz != base).sum()), "из них на хвосте", int((fz[miss] != base[miss]).sum()), "; вне хвоста", int((fz[~miss] != base[~miss]).sum()))
