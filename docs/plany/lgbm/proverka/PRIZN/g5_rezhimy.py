"""G6 (+T5 из G1): обучения шага 2020 членов h22 для сравнения режимов. Только dev (панель `lgbm_h22n.panel`: фильтр при чтении ≤ 2021-12-31).
Хороший режим — вариант A (все строки: действующие F3 / MON), плохой — B (23 пары IRAO), J, D, R13 (случайные 23 строки; M17 года 1,41). Каждое обучение: модель (txt),
gain / split по 234 признакам, вклады TreeSHAP на строках теста 2020-01-02…2020-02-28 (до обвала), сырой ln-прогноз теста. Возобновление: готовое пропускается.
Запуск: python3 -W ignore g5_rezhimy.py --data-root R --budget 480  (повторять до «готово»). n_jobs = 1 (потоков LightGBM 1)."""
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

PLAN = [("A", 42), ("M:A", 42), ("B", 42), ("J", 42), ("R13", 42), ("D", 42), ("M:B", 42), ("A", 43), ("A", 44)]  # 9 обучений
Y = 2020
MODELS = L.OUT / "models"


def stem(v: str, s: int) -> str:
    return f"{v.replace(':', '_')}.s{s}.y{Y}"


def train_one(w: tuple, variant: str, seed: int) -> dict:
    from models_v2.gl3v.lgbm_irao import probe as P, variants as V
    pr, X, y, cols, excl = w
    fit, _, test = P.split(pr, Y)
    base = variant.split(":", 1)[-1]
    drop, w0 = V.rows_of(base, pr, X, y, cols, excl, fit)
    t0 = time.time()
    r = P.fit_model(pr, X, y, cols, Y, seed, drop=drop, w0=w0, mono=variant.startswith("M:"))
    m = r["m"]
    assert pr.loc[r["use"], "tp"].max() <= pd.Timestamp("2018-12-31"), "обучение шага 2020 содержит t⁺ > 2018-12-31"
    bst = m.booster_
    jf = np.where((pr.loc[test, "date"] >= "2020-01-02") & (pr.loc[test, "date"] <= "2020-02-28"))[0]
    contrib = bst.predict(X[np.asarray(test)[jf]], pred_contrib=True, num_threads=1).astype(np.float32)
    MODELS.mkdir(parents=True, exist_ok=True)
    st = stem(variant, seed)
    bst.save_model(str(MODELS / f"{st}.txt"))
    np.save(MODELS / f"{st}.raw.npy", r["raw"])
    np.save(MODELS / f"{st}.shap_JanFeb.npy", contrib)
    pd.DataFrame({"признак": cols, "gain": bst.feature_importance("gain"), "split": bst.feature_importance("split")}).to_csv(MODELS / f"{st}.gain.csv", index=False)
    meta = {"variant": variant, "seed": seed, "year": Y, "n_trees": r["n_trees"], "n_fit": int(len(r["use"])), "n_drop": 0 if drop is None else int(len(drop)),
            "max_tp_fit": str(pr.loc[r["use"], "tp"].max().date()), "m17_year": P.m17(pr, r["test"], r["raw"]), "wall_s": round(time.time() - t0, 1),
            "n_features_model": int(bst.num_feature()), "shap_rows": int(len(jf))}
    (MODELS / f"{st}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def known_answer(w: tuple, variant: str, seed: int, series: str) -> dict:
    """T5: прогноз теста 2020 нашего обучения = сохранённому ряду проекта (data-root) на строках 2020: max |Δ ln F| ≤ 1e-9."""
    pr, _, _, _, _ = w
    from models_v2.gl3v.lgbm_h22a import load
    from models_v2.gl3v.lgbm_h22t import reglam as rg
    from models_v2.gl3v.lgbm_irao import probe as P
    from models_v2.gl3v.t3c3 import fit as f3
    _, _, test = rg.split(pr, Y, f3.noes_spec())
    mine = pd.DataFrame({"date": pr.loc[test, "date"].to_numpy(), "ticker": pr.loc[test, "ticker"].to_numpy(), "mine": np.log(P.f_of(np.load(MODELS / f"{stem(variant, seed)}.raw.npy")))})
    saved = load.read_series(L.R, f"data/regen/gl3v/T3/{series}.h22.s{seed}.parquet")
    saved = saved[saved["date"].dt.year == Y]
    j = mine.merge(saved[["date", "ticker", "f"]], on=["date", "ticker"], how="inner")
    return {"ряд": series, "строк_наше": len(mine), "строк_сохранённое_2020": len(saved), "совпало_по_ключам": len(j), "max_abs_dlnF": float(np.abs(j["mine"] - np.log(j["f"])).max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(L.R))
    ap.add_argument("--budget", type=float, default=480.0)
    ap.add_argument("--known", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    from models_v2.gl3v.lgbm_h22t import rjady
    w = rjady.world(a.data_root)
    pr = w[0]
    assert pr["date"].max() <= L.CUT and pr["tp"].max() <= L.CUT, "панель содержит строки позже 2021-12-31"
    print(f"панель: {len(pr)} пар h22, столбцов {len(w[3])}, макс. дата {pr['date'].max().date()}, макс. t⁺ {pr['tp'].max().date()}", flush=True)
    for v, s in PLAN:
        if (MODELS / f"{stem(v, s)}.json").exists():
            continue
        if time.time() - t0 > a.budget:
            print("бюджет исчерпан; повторить команду", flush=True)
            return
        m = train_one(w, v, s)
        print(f"{v} s{s}: деревьев {m['n_trees']}, M17 года {m['m17_year']:.4f}, {m['wall_s']} с", flush=True)
    if all((MODELS / f"{stem(v, s)}.json").exists() for v, s in PLAN):
        rows = [known_answer(w, "A", 42, "T3c3.NOES"), known_answer(w, "A", 43, "T3c3.NOES"), known_answer(w, "A", 44, "T3c3.NOES"), known_answer(w, "M:A", 42, "T3c11.M22")]
        pd.DataFrame(rows).to_csv(L.OUT / "T5_izvestnyj_otvet.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False))
        print("готово")


if __name__ == "__main__":
    main()
