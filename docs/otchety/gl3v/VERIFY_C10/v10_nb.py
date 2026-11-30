"""VERIFY_C10, G11: «потолок» — соседние точки сетки цепочки HG (параметры LightGBM, числа деревьев, правило выбора, наборы признаков), dev и full 2022–2025.
Запуск: V10_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore v10_nb.py -> stdout, nb_log.txt, v10_nb.csv"""
import io

import numpy as np
import pandas as pd

import v10_core as C
import v10_run_lib as L

LOG = io.StringIO()


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


F = {"dev": C.frame("dev"), "full": C.frame("full")}
HG_IX = [F["dev"]["cols"].index(c) for c in C.HG_COLS]


def run(scope, cols=None, params=None, trees=C.TREES, mode="mean", fixed=None):
    fr = F[scope]
    ix = HG_IX if cols is None else [fr["cols"].index(c) for c in cols]
    p = dict(C.GBM_P)
    p.update(params or {})
    eta, sn = C.walk_g(fr, fr["b0"], fr["X"][:, ix], "gbm", params=p, trees=trees, mode=mode, fixed=fixed)
    return eta, sn


def row(name, **kw):
    out = dict(name=name)
    pts = {}
    for scope in ("dev", "full"):
        kw2 = dict(kw)
        if kw.get("fixed_n") is not None:
            kw2.pop("fixed_n")
            kw2["fixed"] = {Y: kw["fixed_n"] for Y in range(2018, 2026)}
        eta, sn = run(scope, **kw2)
        fr = F[scope]
        key = fr["key"]
        m = C.m17_frame(key, eta)
        mb = C.m17_frame(key, fr["b0"])
        yrs = key["date"].dt.year.to_numpy()
        if scope == "dev":
            r = L.dm_full(key, fr["b0"], eta, 1)
            yb, ye = C.m17_years(key, fr["b0"]), C.m17_years(key, eta)
            out.update(m17_dev=m, adv_dev=100 * (1 - m / mb), p_dev=r["p"], yrs_dev=int((ye < yb).sum()),
                       adv_1819=100 * (1 - C.m17_frame(key, eta, yrs <= 2019) / C.m17_frame(key, fr["b0"], yrs <= 2019)),
                       adv_2021pair=100 * (1 - C.m17_frame(key, eta, yrs >= 2020) / C.m17_frame(key, fr["b0"], yrs >= 2020)))
        else:
            mk = yrs >= 2022
            kk = key[mk].reset_index(drop=True)
            r = L.dm_full(kk, fr["b0"][mk], eta[mk], 1)
            out.update(adv_2225=100 * (1 - C.m17_frame(key, eta, mk) / C.m17_frame(key, fr["b0"], mk)), p_2225=r["p"], m17_full=m)
        pts[scope] = [s["point"] for s in sn]
    out["pts_dev"] = " ".join(f"{x:g}" for x in pts["dev"][1:5])
    out["pts_full"] = " ".join(f"{x:g}" for x in pts["full"][5:])
    P(f"  {name:34s} dev: М17 {out['m17_dev']:.6f} adv {out['adv_dev']:+.3f}% (2018–19 {out['adv_1819']:+.2f}%, 2020–21 {out['adv_2021pair']:+.2f}%) лет лучше {out['yrs_dev']}/4 p {out['p_dev']:.4f} | 2022–25: adv {out['adv_2225']:+.3f}% p {out['p_2225']:.4f} | точки dev {out['pts_dev']}; 2022–25 {out['pts_full']}")
    return out


G4_, G5_, G2_, G11_ = C.G4, C.G5, C.G2, C.G11
rows = []
P("== Соседи HG (dev 2017–2021; 2022–25 — тот же алгоритм на full без пересмотра точки) ==")
rows.append(row("HG (как у автора)"))
P("-- число деревьев и правило выбора")
for n in (50, 100, 200, 400):
    rows.append(row(f"деревьев фиксировано {n}", fixed_n=n))
rows.append(row("правило 'wins'", mode="wins"))
rows.append(row("правило 'best' (без 2 из 3)", mode="best"))
rows.append(row("сетка деревьев (50, 100, 200)", trees=(50, 100, 200)))
rows.append(row("сетка деревьев (100, 200, 400, 800)", trees=(100, 200, 400, 800)))
P("-- параметры LightGBM")
for k, vs in (("learning_rate", (0.02, 0.05)), ("num_leaves", (5, 15)), ("min_data_in_leaf", (200, 800)), ("feature_fraction", (0.6, 1.0)), ("lambda_l2", (1.0, 30.0))):
    for v in vs:
        rows.append(row(f"{k} = {v:g}", params={k: v}))
P("-- наборы признаков")
for nm, cs in (("G4", G4_), ("G5", G5_), ("G2", G2_), ("G4+G5", G4_ + G5_), ("G4+G2", G4_ + G2_), ("G5+G2", G5_ + G2_), ("G4+G5+G2+G11 (21)", G4_ + G5_ + G2_ + G11_), ("G4+G5+G2 без bv_rv, rskew", G4_ + G5_ + ["neg_sh", "morn_sh", "even_sh"])):
    rows.append(row(f"признаки {nm}", cols=cs))
df = pd.DataFrame(rows)
df.to_csv(C.HERE / "v10_nb.csv", index=False)
base = df.iloc[0]
nb = df.iloc[1:]
P("== Сводка ==")
P(f"  HG: adv dev {base.adv_dev:+.3f}%; соседей {len(nb)}; adv dev у соседей: min {nb.adv_dev.min():+.3f}, медиана {nb.adv_dev.median():+.3f}, max {nb.adv_dev.max():+.3f}; соседей лучше HG на dev: {(nb.adv_dev > base.adv_dev).sum()}")
P(f"  лучший сосед на dev: {nb.loc[nb.adv_dev.idxmax(), 'name']} ({nb.adv_dev.max():+.3f}%): превышение над HG {nb.adv_dev.max() - base.adv_dev:+.3f} п.п.; медиана соседей ниже HG на {base.adv_dev - nb.adv_dev.median():+.3f} п.п.")
P(f"  2022–25: HG {base.adv_2225:+.3f}%; соседи min {nb.adv_2225.min():+.3f}, медиана {nb.adv_2225.median():+.3f}, max {nb.adv_2225.max():+.3f}; соседей лучше HG на 2022–25: {(nb.adv_2225 > base.adv_2225).sum()} из {len(nb)}")
P(f"  корреляция (dev adv, 2022–25 adv) по {len(df)} точкам: {np.corrcoef(df.adv_dev, df.adv_2225)[0, 1]:+.2f}")
best_dev = df.loc[df.adv_dev.idxmax()]
P(f"  лучшая по dev точка сетки: {best_dev['name']} (dev {best_dev.adv_dev:+.3f}%) -> на 2022–25 {best_dev.adv_2225:+.3f}% (разница с dev {best_dev.adv_2225 - best_dev.adv_dev:+.3f} п.п.)")
with open(C.HERE / "nb_log.txt", "a", encoding="utf-8") as fh:
    fh.write(LOG.getvalue())
