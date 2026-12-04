"""G8: мутанты (scratch, зерно 42): M1 окно медианы включает день d; M2 признак +1 день; M3 год Y в обучении TR (финальная модель обучена и на парах года Y).
Каждый сравнивается с честным зерном 42 (ряд ансамбля): max |Δ ln F|, М17 full. Для M3 дополнительно: охрана закрытой функции t3c10.fit.fit_step роняет выполнение."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/H1F")
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

import pc
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3c10 import fit as t3fit

S = 42
honest_parts = {Y: pickle.load(open(pc.step_paths("honest", S, Y), "rb")) for Y in pc.YEARS}
H = pc.assemble(honest_parts)["ens"]
LH = pc.losses(H)
mh = pc.m17(LH)
print(f"честное зерно 42: М17 full {mh:.6f}")
base = pc.m17(pc.losses(pc.f2f_base()))
res = {}


def report(name, ens, extra=""):
    d = float(np.abs(np.log(ens.sort_values(["ticker", "date"])["f"].to_numpy()) - np.log(H.sort_values(["ticker", "date"])["f"].to_numpy())).max())
    q = pc.m17(pc.losses(ens))
    res[name] = (d, q)
    print(f"{name}: max|Δ ln F| = {d:.4f}; М17 full {q:.6f} (Δ к честному {q - mh:+.6f}, {100 * (1 - q / mh):+.2f} % к честному); к F2f {100 * (1 - q / base):+.2f} % {extra}")


for tag, name in (("mut_incl_d", "M1 окно медианы включает день d"), ("mut_plus1", "M2 признак +1 день")):
    parts = {Y: pickle.load(open(pc.step_paths(tag, S, Y), "rb")) for Y in pc.YEARS}
    report(name, pc.assemble(parts)["ens"])

# M3: год Y в обучении TR
inp, _ = pc.inputs()
pr, X, y, off, valid, cols = inp
F = pd.read_parquet(pc.SCR / "mine_vol_full.parquet")
X2 = np.hstack([X, pc.attach(pr, F)])
sp = {**pc.spec_full(), "hp": {"n_jobs": pc.THREADS}}


def tr_year_in_train(Y):
    fit, es, test, ref = eng.make_split(pr, Y, sp)
    m = lgb.LGBMRegressor(**eng._params(sp, 1, S, Y)).fit(X2[fit], y[fit], eval_set=[(X2[es], y[es])], callbacks=[lgb.early_stopping(core.PATIENCE, verbose=False)])
    bi = int(m.best_iteration_ or 0)
    ref_m = np.union1d(ref, test)                      # МУТАНТ: пары года Y (цели года Y) в финальной модели
    mf = lgb.LGBMRegressor(**eng._params(sp, 1, S, Y, max(1, bi))).fit(X2[ref_m], y[ref_m])
    keys = ["date", "ticker"]
    te = pr.loc[test, keys].assign(rv=pr.loc[test, "y"].to_numpy(), f=eng._pred(mf, X2, test))
    te = te.merge(pr[["date", "ticker", "tp"]], on=keys, how="left")
    ed = pr.loc[es, keys].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=eng._pred(m, X2, es), step=Y)
    return {"test": te, "es": ed}


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    parts = {Y: {"chain": honest_parts[Y]["chain"], "tr": tr_year_in_train(Y)} for Y in pc.YEARS}
report("M3 год Y в обучении TR", pc.assemble(parts)["ens"])

# охрана закрытой функции: подмена make_split так, чтобы ref включал год Y
orig = eng.make_split


def bad_split(pr_, Y, spec):
    fit, es, test, ref = orig(pr_, Y, spec)
    return fit, es, test, np.union1d(ref, test)


eng.make_split = bad_split
try:
    t3fit.fit_step(pr, X2, y, 2019, sp, S, True)
    caught = False
except AssertionError as e:
    caught = True
    print("охрана t3c10.fit.fit_step при подмене ref (включает год Y): AssertionError:", str(e)[:100])
finally:
    eng.make_split = orig
print("охрана автора роняет M3:", caught)
ok = all(v[0] > 1e-6 for v in res.values()) and caught
print("G8", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
