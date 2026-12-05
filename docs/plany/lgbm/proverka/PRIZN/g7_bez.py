"""G7: «без заглядывающих» — переобучение членов h22 (F3 = NOES, MON = M22) без столбцов, признанных заглядывающими (список — `prizn_lib.FLAGGED`), все шаги dev 2017–2021,
зёрна 42/43/44; затем H22-11.ENS.K под слоями (срез → пол → потолок → календарь) тем же кодом проекта (`lgbm_h22m.pipeline`, без правки): подмена столбцов f3 / mon кадра.
Описательно, без лечения. Только dev. Режимы: --fit (возобновляемо, --budget сек) | --status | --score. Сценарии --drop all|own|ext (36 / 12 / 24 столбца).
Схема обучения шага — как `lgbm_irao.probe` (P-деление, n = n_json, gbdt, без остановки, n_jobs = 1); отличается только набор столбцов."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
import prizn_lib as L  # noqa: E402

YEARS, SEEDS, KINDS = (2017, 2018, 2019, 2020, 2021), (42, 43, 44), ("F3", "MON")
DROP = {"all": L.FLAGGED_ALL, "own": L.FLAGGED_OWN, "ext": L.FLAGGED_EXT, "unk": L.UNCLEAR}
IDX16 = [c for c in L.FLAGGED_EXT if "eem" not in c]
DROP.update({"tt_own": L.FLAGGED_OWN, "tt_idx": IDX16, "tt_all": L.FLAGGED_OWN + IDX16})  # g7b: не удаление, а очистка столбцов на строках теста (модели не меняются)
_POOL = [c for c in L.feature_cols() if c not in L.FLAGGED_ALL]
for _k in (1, 2, 3):  # контроль «лотерея режима»: те же 36 столбцов, но случайные из незаглядывающих (генератор 1000 + k)
    DROP[f"rnd{_k}"] = sorted(np.random.default_rng(1000 + _k).choice(_POOL, size=len(L.FLAGGED_ALL), replace=False).tolist())


def path(scn: str, kind: str, seed: int, Y: int, ext: str = "npy") -> Path:
    return L.OUT / f"bez_{scn}" / f"{kind}.s{seed}.y{Y}.{ext}"


def fit_all(scn: str, budget: float) -> None:
    import lightgbm as lgb
    from models_v2.gl3v.lgbm_h22t import rjady
    from models_v2.gl3v.lgbm_irao import probe as P
    t0 = time.time()
    pr, X, y, cols, excl = rjady.world(L.R)
    assert pr["date"].max() <= L.CUT and pr["tp"].max() <= L.CUT
    keep = [j for j, c in enumerate(cols) if c not in DROP[scn]]
    kcols = [cols[j] for j in keep]
    assert len(cols) - len(kcols) == len(DROP[scn]), (len(cols), len(kcols), len(DROP[scn]))
    (L.OUT / f"bez_{scn}").mkdir(parents=True, exist_ok=True)
    for Y in YEARS:
        for kind in KINDS:
            for s in SEEDS:
                if path(scn, kind, s, Y, "json").exists():
                    continue
                if time.time() - t0 > budget:
                    print("бюджет исчерпан; повторить команду", flush=True)
                    return
                fit, _, test = P.split(pr, Y)
                p = P.params(kcols, s, Y, mono=(kind == "MON"))
                assert pr.loc[fit, "tp"].max() <= pd.Timestamp(Y - 2, 12, 31), "обучение содержит t⁺ после 31.12.(Y−2)"
                m = lgb.LGBMRegressor(**p).fit(X[:, keep][fit], y[fit])
                raw = m.predict(X[:, keep][test])
                np.save(path(scn, kind, s, Y), raw)
                np.save(path(scn, kind, s, Y, "idx.npy"), np.asarray(test))
                path(scn, kind, s, Y, "json").write_text(json.dumps({"scn": scn, "kind": kind, "seed": s, "year": Y, "n_cols": len(kcols), "n_trees": int(m.booster_.num_trees()),
                                                                     "n_fit": int(len(fit)), "max_tp_fit": str(pr.loc[fit, "tp"].max().date())}))
                print(f"{scn} {kind} s{s} {Y}: деревьев {m.booster_.num_trees()}", flush=True)
    print("готово")


def status(scn: str) -> int:
    n = sum(path(scn, k, s, Y, "json").exists() for Y in YEARS for k in KINDS for s in SEEDS)
    print(f"сценарий {scn}: обучений готово {n} из {len(YEARS) * len(KINDS) * len(SEEDS)}")
    return n


def score(scn: str) -> None:
    from models_v2.gl3v.common import evalq, m17
    from models_v2.gl3v.lgbm_h22g import run
    from models_v2.gl3v.lgbm_h22m import pipeline, window as W
    from models_v2.gl3v.lgbm_h22t import rjady
    pr = rjady.world(L.R)[0]
    cand = W.CANDS["H22-11.ENS.K"]
    o = pipeline.build(L.R, W.DEV, cand, "pit")
    e, D = o["e"], o["e"].D
    base = run.m17_of(D, o["f"], run.YEARS_DEV)
    print(f"известный ответ: ENS.K М17 dev = {base:.6f} (ожидание 0,434424)")
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    ser = {}
    for kind in KINDS:
        for s in SEEDS:
            parts = []
            for Y in YEARS:
                te = np.load(path(scn, kind, s, Y, "idx.npy"))
                parts.append(pd.Series(np.load(path(scn, kind, s, Y)), index=pd.MultiIndex.from_frame(pr.loc[te, ["date", "ticker"]])))
            v = pd.concat(parts)
            ser[(kind, s)] = np.exp(v.reindex(idx).to_numpy())
            assert np.isfinite(ser[(kind, s)]).all(), "ключи рядов не совпали с кадром"
    keep = {c: D[c].to_numpy().copy() for c in ("f3", "mon")}
    def stored(stem: str, s: int) -> np.ndarray:  # сохранённый ряд зерна (dev, чтение с фильтром даты), по ключам кадра
        t = L.read_dev(L.R / f"data/regen/gl3v/T3/{stem}.h22.s{s}.parquet", "date", ["date", "ticker", "f"]).set_index(["date", "ticker"])["f"]
        return t.reindex(idx).to_numpy()
    seeds_base = {s: (stored("T3c3.NOES", s), stored("T3c11.M22", s)) for s in SEEDS}

    def final(f3, mon):
        D["f3"], D["mon"] = f3, mon
        return run.series_of(cand.base, e)["ENS"]

    geo = lambda a: np.exp(np.mean([np.log(x) for x in a], axis=0))  # noqa: E731
    f_bez = final(geo([ser[("F3", s)] for s in SEEDS]), geo([ser[("MON", s)] for s in SEEDS]))
    f_base = final(keep["f3"], keep["mon"])
    assert abs(run.m17_of(D, f_base, run.YEARS_DEV) - base) < 1e-12
    rows = [{"ряд": "ENS.K (действующая)", "М17_dev": base, **{str(y): run.m17_of(D, f_base, (y,)) for y in run.YEARS_DEV}},
            {"ряд": (f"очищены на тесте ({scn}, {len(DROP[scn])} столбцов; модели те же)" if scn.startswith("tt_") else f"без заглядывающих ({scn}, {len(DROP[scn])} столбцов)"), "М17_dev": run.m17_of(D, f_bez, run.YEARS_DEV), **{str(y): run.m17_of(D, f_bez, (y,)) for y in run.YEARS_DEV}}]
    for s in SEEDS:
        fb, fz = final(seeds_base[s][0], seeds_base[s][1]), final(ser[("F3", s)], ser[("MON", s)])
        rows += [{"ряд": f"ENS.K зерно {s}", "М17_dev": run.m17_of(D, fb, run.YEARS_DEV), **{str(y): run.m17_of(D, fb, (y,)) for y in run.YEARS_DEV}},
                 {"ряд": f"без заглядывающих зерно {s}", "М17_dev": run.m17_of(D, fz, run.YEARS_DEV), **{str(y): run.m17_of(D, fz, (y,)) for y in run.YEARS_DEV}}]
    t = pd.DataFrame(rows)
    eff = pd.DataFrame({"эффект_%_плюс_лучше_у_«без»": [100 * (t.iloc[2 * i]["М17_dev"] - t.iloc[2 * i + 1]["М17_dev"]) / t.iloc[2 * i]["М17_dev"] for i in range(4)]},
                       index=["все 3 зерна", "зерно 42", "зерно 43", "зерно 44"])
    yr = {y: 100 * (t.iloc[0][str(y)] - t.iloc[1][str(y)]) / t.iloc[0][str(y)] for y in run.YEARS_DEV}
    L.OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(L.OUT / f"G7_bez_{scn}.csv", index=False, encoding="utf-8")
    print(t.round(6).to_string(index=False))
    print(eff.round(2).to_string())
    print("эффект по годам, % (плюс — «без заглядывающих» лучше):", {k: round(v, 2) for k, v in yr.items()})
    for nm, ff in (("ENS.K", f_base), ("без", f_bez)):
        L2 = evalq.align({"a": D[["date", "ticker", "rv"]].assign(f=np.asarray(ff, float))})
        pt = m17.per_ticker(L2, ["a"], list(run.YEARS_DEV))["a"]
        pd.Series(pt).to_csv(L.OUT / f"G7_bez_{scn}_po_bumagam_{'base' if nm == 'ENS.K' else 'bez'}.csv", header=["QLIKE"], encoding="utf-8")
    pb = pd.read_csv(L.OUT / f"G7_bez_{scn}_po_bumagam_base.csv", index_col=0)["QLIKE"]
    pz = pd.read_csv(L.OUT / f"G7_bez_{scn}_po_bumagam_bez.csv", index_col=0)["QLIKE"]
    print(f"бумаг, где «без» лучше действующей: {(pz < pb).sum()} из {len(pb)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(L.R))
    ap.add_argument("--drop", default="all", choices=list(DROP))
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--budget", type=float, default=540.0)
    a = ap.parse_args()
    if a.status:
        status(a.drop)
    if a.fit:
        fit_all(a.drop, a.budget)
    if a.score:
        score(a.drop)


if __name__ == "__main__":
    main()
