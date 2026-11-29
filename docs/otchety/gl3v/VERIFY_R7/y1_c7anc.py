"""Р5-VER7 (а): независимое применение C7 ANC h5 при заданных помесячных w из снимка rfit.
ln F = ln F0 + S_i(w*l), l = ln(sqrt(X*L)/F0), S_i(h) = clip(h; min_T h, max_T h) - ln mean_T exp(clip) — по бумаге i,
T_i = закрытые пары бумаги i (t+ < D) расширяющегося пула. Неактивный месяц или w = 0: ln F = ln F0.
Ядро — VERIFY_R6/w1_core.py (свой код; модули gl3v не импортируются). Результат -> y1_result.pkl.
Запуск: python3 -W ignore y1_c7anc.py"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

T4 = C.G / "T4"
u = pickle.load(open(T4 / "T4C7H5.full_h5_O.pkl", "rb"))
key = u["key"].copy()
key["i"] = np.arange(len(key))
rf = u["rfit"]


def lnmean(v):
    b, fs = v
    return b, np.mean([np.log(f) for f in fs], axis=0)


def on_key(v, name):
    b, lf = lnmean(v)
    d = b[["date", "ticker", "rv"]].copy()
    d[name] = lf
    m = key[["date", "ticker", "y", "i"]].merge(d, on=["date", "ticker"], how="left", validate="1:1")
    assert m[name].notna().all(), name
    return m.sort_values("i")[name].to_numpy(), m.sort_values("i").rv.to_numpy()


vx, vl, vc = C.exact(5, "XGBoost"), C.exact(5, "LightGBM"), C.rec(5, "HAR-C")
print("версии: X", vx["series_id"], vx["kl"], "| L", vl["series_id"], vl["kl"], "| ядро", vc["series_id"], vc["kl"])
lx, rvx = on_key(C.load_ver(vx), "lx")
ll, rvl = on_key(C.load_ver(vl), "ll")
lc, rvc = on_key(C.load_ver(vc), "lc")
y = key.y.to_numpy()
print("ключ pkl = ключи трёх файлов (36488?):", len(key), " max|rv-y| X/L/HARC:", np.abs(rvx - y).max(), np.abs(rvl - y).max(), np.abs(rvc - y).max())
F0, F = u["series"]["F0"], u["series"]["F"]
print("ядро pkl F0 против моего ln(HAR-C KL1 из FIX): max|d| =", np.abs(F0 - lc).max(), " B0 == F0:", np.array_equal(u["series"]["B0"], F0))

ell = 0.5 * (lx + ll) - F0           # якорь ℓ (ядро — ряд pkl F0)
ell_c = 0.5 * (lx + ll) - lc         # то же с моим ядром
print("max|ell(pkl F0) - ell(FIX HARC)| =", np.abs(ell - ell_c).max())


MUT = int(sys.argv[sys.argv.index("--mutant") + 1]) if "--mutant" in sys.argv else 0
# мутанты (подложенные ошибки в применении): 1 — пул T включает пары с t+ = D; 2 — S по пулу всех бумаг вместо бумаги; 3 — ℓ дня d+1 вместо d;
# 4 — без нормировки (ln A = clip(wℓ)); 5 — без обрезки при выпуске (min/max по T заменены на ±inf — эквивалент по построению, ожидается «не поймана»); 6 — w месяца сдвинут на предыдущий.


def apply(ell, F0, rf, key):
    out = F0.copy()
    if MUT == 3:
        ell = pd.Series(ell).groupby(key.ticker.to_numpy()).shift(-1).fillna(0.0).to_numpy()
    date, tick, tp = key.date.to_numpy(), key.ticker.to_numpy(), key.tp.to_numpy()
    Ds = pd.to_datetime(rf["D"]).to_numpy()
    nxt = np.r_[Ds[1:], np.datetime64("2100-01-01")]
    info = []
    for k in range(len(rf)):
        r = rf.iloc[k]
        pr = json.loads(r["params"])
        w = float(pr.get("w", 0.0)) if r["active"] else 0.0
        if MUT == 6 and k > 0:
            w = float(json.loads(rf.iloc[k - 1]["params"]).get("w", 0.0)) if rf.iloc[k - 1]["active"] else 0.0
        in_m = (date >= Ds[k]) & (date < nxt[k])
        if not in_m.any():
            continue
        dev = 0.0
        npairs = 0
        if w > 0:
            for t in np.unique(tick[in_m]):
                pm = (tick == t) & ((tp <= Ds[k]) if MUT == 1 else (tp < Ds[k]))
                if MUT == 2:
                    pm = tp < Ds[k]
                npairs += int(pm.sum())
                h = w * ell[pm]
                lo, hi = h.min(), h.max()
                sel = in_m & (tick == t)
                c = np.clip(w * ell[sel], lo, hi)
                m_T = 0.0 if MUT == 4 else np.log(np.mean(np.exp(h)))    # на T клип тождественен
                out[sel] = F0[sel] + c - m_T
                dev = max(dev, abs(np.mean(np.exp(h - m_T)) - 1.0))
        info.append((str(Ds[k])[:10], bool(r["active"]), w, int(in_m.sum()), npairs, int(r["n_pairs"]), dev))
    return out, info


Fm, info = apply(ell, F0, rf, key)
Fm_c, _ = apply(ell_c, lc, rf, key)
dF = np.abs(Fm - F)
print("ПРИМЕНЕНИЕ: max|ln F мой - ln F pkl| =", dF.max(), " строк > 1e-9:", int((dF > 1e-9).sum()), " >1e-12:", int((dF > 1e-12).sum()))
print("с ядром из FIX (вместо pkl F0): max|d| =", np.abs(Fm_c - F).max())
act = [i for i in info if i[2] > 0]
print("месяцев с w > 0:", len(act), " w в [0,1]:", all(0 <= i[2] <= 1 for i in act), " w среднее:", np.mean([i[2] for i in act]))
bad_np = [i for i in act if i[4] != i[5] * (i[4] and 1)]
print("n_pairs: мой пул vs rfit (по месяцам w>0, разность):", sorted({i[4] - i[5] for i in act}))
print("max |mean_T A - 1| (мой), по месяцам:", max(i[6] for i in act))
print("rfit.level_dev max:", rf.level_dev.max())

# M17
kd = key.assign(F=F, Fm=Fm, F0=F0, ly=np.log(np.clip(y, 1e-300, None)))
kd["rv"] = y


def q(fl, y):
    r = y / np.exp(fl)
    return r - np.log(r) - 1


kd["q_f"], kd["q_m"], kd["q_0"] = q(F, y), q(Fm, y), q(F0, y)
ok = (kd.rv > 0)


def m17(d, c):
    return float(d.groupby("ticker")[c].mean().mean())


full = kd[ok & (kd.date >= "2017-01-01") & (kd.date <= "2025-12-31")]
dev_t = full[full.tp <= "2021-12-31"]
dev_d = full[full.date <= "2021-12-31"]
res = {}
for nm, d in (("full(даты 2017-2025)", full), ("dev(t+<=2021)", dev_t), ("dev(даты<=2021)", dev_d)):
    res[nm] = (m17(d, "q_f"), m17(d, "q_m"), m17(d, "q_0"), len(d))
    print(f"M17 {nm:22s} n={len(d):6d} запись(F pkl) {res[nm][0]:.6f}  мой {res[nm][1]:.6f}  ядро F0 {res[nm][2]:.6f}")
if MUT:
    print(f"МУТАНТ {MUT}: поймана" if dF.max() > 1e-9 else f"МУТАНТ {MUT}: НЕ поймана")
else:
    pickle.dump(dict(key=key, F=F, Fm=Fm, F0=F0, ell=ell, lx=lx, ll=ll, lc=lc, info=info, res=res), open(H / "y1_result.pkl", "wb"))
