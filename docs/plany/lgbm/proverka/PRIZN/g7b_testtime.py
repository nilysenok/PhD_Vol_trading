"""G7b: очистка заглядывающих столбцов НА СТРОКАХ ТЕСТА без смены моделей (исключает «лотерею режима» переобучения): F3 и MON обучаются как действующие (все строки, 234 столбца; известный ответ —
ряды совпадают побайтно с сохранёнными, T5), прогноз теста считается трижды: на матрице проекта (оригинал) и на матрице с очищенными столбцами тест-строк:
  tt_own — 12 собственных столбцов дня d заменены значениями features_pit_v3 (срез 18:50) на всех строках теста;
  tt_idx — 16 столбцов RVI и CNYRUB_TOM на датах «вечер в матрице» / patched заменены значениями моей пересборки по срезу 18:50 (`prizn_lib.rebuild`);
  tt_all — оба. EEM (дивиденд-корректировка) очистить нельзя — не трогается. Файлы: data/regen/gl3v_lgbm/prizn/bez_<вариант>/ (формат g7_bez, счёт — `g7_bez.py --score --drop tt_*`).
Запуск: g7b_testtime.py --fit --budget 540 (возобновляемо)."""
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
import g7_bez as G  # noqa: E402

VARS = ("orig", "tt_own", "tt_idx", "tt_all")


def purified(pr, X, cols) -> dict:
    """Матрицы X с очищенными столбцами (только строки пар; обучающие строки тоже заменяются, но модель обучается на X)."""
    pit = L.read_dev(L.R / "data/regen/features_pit_v3.parquet", "date", ["date", "ticker"] + L.FLAGGED_OWN).set_index(["date", "ticker"])
    keys = pd.MultiIndex.from_frame(pr[["date", "ticker"]])
    j = {c: i for i, c in enumerate(cols)}
    Xo = X.copy()
    for c in L.FLAGGED_OWN:
        v = pit[c].reindex(keys).to_numpy(float)
        ok = np.isfinite(v)
        Xo[ok, j[c]] = v[ok]
    cal, raw = L.calendar(), L.load_raw()
    full = L.rebuild(cal, raw)
    ev = pd.read_csv(L.OUT / "VECHER_indeksy_daty.csv", parse_dates=["date"])
    ev = ev[ev["kind"].str.startswith(("patched", "ВЕЧЕР"))]
    Xi, n_rep = X.copy(), 0
    for t in ("RVI", "CNYRUB_TOM"):
        dts = set(ev.loc[ev["index"] == t, "date"])
        rows = np.where(pr["date"].isin(dts).to_numpy())[0]
        for c in [c for c in G.IDX16 if c in (f"rv_{t}", f"close_{t}") or c.startswith(f"idx_{t}_")]:
            v = full[c].reindex(pr["date"].iloc[rows]).to_numpy(float)
            ok = np.isfinite(v)
            Xi[rows[ok], j[c]] = v[ok]
            n_rep += int(ok.sum())
    Xa = Xo.copy()
    for c in G.IDX16:
        Xa[:, j[c]] = Xi[:, j[c]]
    print(f"очищено ячеек: собственные {int((Xo != X).sum())}, индексы {int((Xi != X).sum())} (замен {n_rep})", flush=True)
    return {"orig": X, "tt_own": Xo, "tt_idx": Xi, "tt_all": Xa}


def fit(budget: float) -> None:
    import lightgbm as lgb
    from models_v2.gl3v.lgbm_h22t import rjady
    from models_v2.gl3v.lgbm_irao import probe as P
    t0 = time.time()
    pr, X, y, cols, excl = rjady.world(L.R)
    assert pr["date"].max() <= L.CUT and pr["tp"].max() <= L.CUT
    Xs = purified(pr, X, cols)
    for v in VARS:
        (L.OUT / f"bez_{v}").mkdir(parents=True, exist_ok=True)
    for Y in G.YEARS:
        for kind in G.KINDS:
            for s in G.SEEDS:
                if G.path("tt_all", kind, s, Y, "json").exists():
                    continue
                if time.time() - t0 > budget:
                    print("бюджет исчерпан; повторить команду", flush=True)
                    return
                fit_i, _, test = P.split(pr, Y)
                m = lgb.LGBMRegressor(**P.params(cols, s, Y, mono=(kind == "MON"))).fit(X[fit_i], y[fit_i])
                for v in VARS:
                    np.save(G.path(v, kind, s, Y), m.predict(Xs[v][test]))
                    np.save(G.path(v, kind, s, Y, "idx.npy"), np.asarray(test))
                    if v != "orig":
                        G.path(v, kind, s, Y, "json").write_text(json.dumps({"scn": v, "kind": kind, "seed": s, "year": Y, "n_trees": int(m.booster_.num_trees())}))
                print(f"{kind} s{s} {Y}: деревьев {m.booster_.num_trees()}", flush=True)
    print("готово")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fit", action="store_true"); ap.add_argument("--budget", type=float, default=540.0)  # noqa: E702
    a = ap.parse_args()
    if a.fit:
        fit(a.budget)
