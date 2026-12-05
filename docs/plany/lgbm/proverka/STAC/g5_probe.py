"""G5 / G6: пробы-обучения члена (F3, MON) на своих матрицах. Шаги 2019 и 2021, зерно 42, полный набор строк, настройки прежние (`lgbm_irao.probe.params`: json, gbdt, n = 1471, без остановки, n_jobs = 1).
Только dev (отказ при дате позже 2021-12-31). Ряды: `data/regen/gl3v_lgbm/prov_stac/probe.<P>.<член>.y<год>.s42.npy` + .json; готовые не пересчитываются (возобновление); бюджет секунд на команду.

Пробы (GIPOTEZY.md): P0 все 234 как есть (известный ответ) · P1 моя сборка 271 · P2 P1 + индекс времени · P3 собственные + 71 уровень как есть · P4 собственные + 140 стационарных как есть ·
P5 P1 с ранней остановкой по двум последним годам обучения · P6 собственные + 108 преобразованных · P7 собственные + 140 + 108 преобразованных, переставленных по датам (контроль) · P8 собственные + индекс времени.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as L  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.gl3v.lgbm_irao import probe as P  # noqa: E402
from models_v2.gl3v.t3 import eng  # noqa: E402

MEMBERS = ("F3", "MON")
RNG_PERM = 20261205


def paths(p: str, mem: str, Y: int, tag: str = ""):
    base = L.OUT / f"probe.{p}{tag}.{mem}.y{Y}.s{L.SEED}"
    return base.with_suffix(".npy"), base.with_suffix(".json")


def columns(pn: pd.DataFrame, cols61: list) -> dict:
    ext = L.ext_cols()
    own = L.own_cols()
    new108 = [c for c in cols61 if "__" in c]
    sta140 = [c for c in ext if L.my_class(c) == "sta"]
    lv71 = [c for c in ext if L.my_class(c) in ("lvl", "der")]
    slow = [c for c in new108 if c.endswith("__d66") or c.endswith("__dev252")]
    fast = [c for c in new108 if c.endswith("__d5") or c.endswith("__d22")]
    return {"P1": cols61, "P2": cols61 + ["tidx"], "P3": own + lv71, "P4": own + sta140, "P5": cols61, "P6": own + new108,
            "P7": own + sta140 + [c + "__perm" for c in new108], "P8": own + ["tidx"], "P9": own + sta140 + lv71 + new108, "P10": own + sta140 + slow, "P11": own + sta140 + fast, "P10n": own + sta140 + slow}


def prep(pn: pd.DataFrame, cols61: list) -> pd.DataFrame:
    """Панель с индексом времени и переставленными по датам преобразованными столбцами (до заполнения пустых)."""
    dates = np.sort(pn["date"].unique())
    pn = pn.assign(tidx=pn["date"].map({d: i for i, d in enumerate(dates)}).astype(float))
    new108 = [c for c in cols61 if "__" in c]
    ds = L.date_series(pn, new108)
    perm = np.random.default_rng(RNG_PERM).permutation(len(ds))
    pm = pd.DataFrame(ds.to_numpy()[perm], index=ds.index, columns=[c + "__perm" for c in new108])
    return pn.join(pm, on="date")


def fit_es(pr, X, y, cols, Y, seed, mono):
    """P5: остановка по QLIKE на последних двух годах обучающего окна; затем пересчёт на всём обучении с n = лучшей итерации. (модель остановки, модель пересчёта, meta)."""
    fit_all = np.flatnonzero((pr["tp"] <= pd.Timestamp(Y - 2, 12, 31)).to_numpy())
    es_start = pd.Timestamp(Y - 3, 1, 1)
    es = fit_all[(pr["date"].to_numpy()[fit_all] >= np.datetime64(es_start))]
    fit_a = fit_all[(pr["tp"].to_numpy()[fit_all] < np.datetime64(es_start)) & (pr["date"].to_numpy()[fit_all] < np.datetime64(es_start))]
    p = P.params(cols, seed, Y, mono)
    p["metric"] = "None"
    m = lgb.LGBMRegressor(**p).fit(X[fit_a], y[fit_a], eval_set=[(X[es], y[es])], eval_metric=eng.qlike_eval, callbacks=[lgb.early_stopping(50, verbose=False)])
    bi = int(m.best_iteration_ or m.booster_.num_trees())
    test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
    p2 = P.params(cols, seed, Y, mono, n=max(1, bi))
    m2 = lgb.LGBMRegressor(**p2).fit(X[fit_all], y[fit_all])
    return m.predict(X[test]), m2.predict(X[test]), {"n_fit_a": len(fit_a), "n_es": len(es), "n_fit_all": len(fit_all), "best_iteration": bi, "n_trees_es_model": int(m.booster_.num_trees()),
                                                       "n_trees": int(m2.booster_.num_trees())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--data-root", default=str(L.R))
    ap.add_argument("--years", default="2019,2021")
    ap.add_argument("--budget", type=float, default=520.0)
    ap.add_argument("--dropwarm", action="store_true", help="убрать из обучения строки прогрева (дата ≤ 2014-11-27); файлы с суффиксом _w")
    a = ap.parse_args()
    if Path(a.data_root) != L.R:
        raise SystemExit("отказ: data-root не тот")
    t0 = time.time()
    L.OUT.mkdir(parents=True, exist_ok=True)
    years = [int(v) for v in a.years.split(",")]
    from models_v2.gl3v.lgbm_h22n import panel as PP
    pn = L.load_panel()
    pn61, cols61 = L.transform61(pn)
    pn61 = prep(pn61, cols61)
    cc = columns(pn61, cols61)
    allcols = sorted({c for v in cc.values() for c in v})
    slow_cols = [c for c in cols61 if c.endswith("__d66") or c.endswith("__dev252")]
    slow_raw = pn61[slow_cols].copy()  # до заполнения (для пробы P10n: пустые остаются пустыми, LightGBM сам выбирает сторону)
    L.fill_median(pn61, allcols)
    pr = pn61[pn61["y22"].notna()].copy()
    pr["y"], pr["tp"] = pr["y22"], pr["tp22"]
    pr = pr.reset_index(drop=True)
    if pr["tp"].max() > L.CUT or pr["date"].max() > L.CUT:
        raise SystemExit("отказ: пары позже 2021-12-31")
    yv = np.log(pr["y"].to_numpy(float) + 1e-10)
    for p in a.probe.split(","):
        if p == "P0":
            pr0, X0, y0, c0 = PP.build_matrix(L.R)
            cur = (pr0, X0, y0, list(c0))
        elif p == "P1x":  # матрица проверяемого листа (для сверки обучения побитно к сохранённому H22-61 b00 s42; не моя сборка)
            from models_v2.gl3v.lgbm_h22s import matrix as MX
            pr0, X0, y0, c0 = MX.build(L.R, "H22-61")
            cur = (pr0, X0, y0, list(c0))
        elif p == "P10n":
            prn = pr.copy()
            prn[slow_cols] = slow_raw.to_numpy()[pn61["y22"].notna().to_numpy()]
            Xn = prn[cc[p]].to_numpy(float)
            Xn = np.where(np.isinf(Xn), 0.0, Xn)  # пустые остаются NaN только в 54 медленных; остальные уже заполнены медианой
            cur = (pr, Xn, yv, cc[p])
        else:
            cur = (pr, np.nan_to_num(pr[cc[p]].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0), yv, cc[p])
        prx, X, y, cols = cur
        for Y in years:
            for mem in MEMBERS:
                tags = ("", "_refit") if p == "P5" else (("_w",) if a.dropwarm else ("",))
                if all(paths(p, mem, Y, t)[0].exists() for t in tags):
                    continue
                if time.time() - t0 > a.budget:
                    print("бюджет команды исчерпан — возобновить той же командой")
                    return
                t1 = time.time()
                if p == "P5":
                    r_es, r_re, meta = fit_es(prx, X, y, cols, Y, L.SEED, mem == "MON")
                    for tag, raw in (("", r_es), ("_refit", r_re)):
                        npy, js = paths(p, mem, Y, tag)
                        np.save(npy, raw)
                        js.write_text(json.dumps({**meta, "probe": p + tag, "member": mem, "year": Y, "wall_s": round(time.time() - t1, 1), "n_inputs": len(cols), "models_trained": 1 if tag == "" else 1}))
                else:
                    drop = np.flatnonzero((prx["date"] <= pd.Timestamp("2014-11-27")).to_numpy()) if a.dropwarm else None  # прогрев: первые сессии панели (до последней даты с пустыми в преобразованных)
                    r = P.fit_model(prx, X, y, cols, Y, L.SEED, mono=(mem == "MON"), drop=drop)
                    if prx["tp"].iloc[r["use"]].max() > pd.Timestamp(Y - 2, 12, 31) or prx["date"].iloc[r["test"]].min().year != Y:
                        raise SystemExit("отказ: PIT-границы пробы")
                    npy, js = paths(p, mem, Y, "_w" if a.dropwarm else "")
                    np.save(npy, r["raw"])
                    js.write_text(json.dumps({"probe": p, "member": mem, "year": Y, "n_trees": r["n_trees"], "wall_s": r["wall_s"], "n_inputs": len(cols), "n_use": int(len(r["use"])),
                                              "n_test": int(len(r["test"])), "max_tp_fit": str(prx["tp"].iloc[r["use"]].max().date()), "models_trained": 1}))
                print(f"{p} {mem} y{Y} готов за {time.time() - t1:.0f} с", flush=True)
    print("команда выполнена")


if __name__ == "__main__":
    main()
