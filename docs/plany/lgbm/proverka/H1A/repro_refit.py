"""G5: переобучение «+ оба», зерно 42, пять шагов — своим вызовом закрытого прохода (c2core.matrix2, c2core.fit_one, post.apply_k) со СВОИМИ признаками
(scratch/mine_features.parquet из repro_feats.py). Один процесс, n_jobs = 3. Функция `refit` используется и мутантами (repro_mut.py)."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t3 import c2core, post

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h1a")
data.FEATURES_PIT_V3 = EXT / "data/regen/features_pit_v3.parquet"
SPEC = json.loads(Path("docs/otchety/gl3v/T3/C2/chain_h1.json").read_text())["spec"]
NAMES = ["vol20", "vol60", "lx", "lx5"]


def refit(F, names=NAMES, seed=42, threads=3, years=range(2017, 2022), by="date"):
    """F — таблица (date, ticker, names…). by='date' — ключ строки d (боевое подключение); by='tp' — мутант «со строки t⁺»."""
    pr, X, y, off, valid, _ = c2core.matrix2(1, SPEC["feat"], "ln", "dev")
    assert pr["tp"].max() <= pd.Timestamp("2021-12-31") and pr["date"].max() <= pd.Timestamp("2021-12-31")
    key = pr[["ticker", by]].rename(columns={by: "date"})
    Z = key.merge(F[["date", "ticker"] + list(names)], on=["date", "ticker"], how="left", validate="many_to_one")[list(names)].to_numpy(float)
    X2 = np.hstack([X, Z])
    parts = [c2core.fit_one(pr, X2, y, off, valid, Y, {**SPEC, "hp": {"n_jobs": threads}}, 1, seed) for Y in years]
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es = pd.concat([q["es"] for q in parts], ignore_index=True)
    return post.apply_k("K1p", fc, es), [q["meta"] for q in parts]


def m17_effect(fc, base_fc):
    def m17(d):
        q = (d["rv"] / d["f"]) - np.log(d["rv"] / d["f"]) - 1
        return q.groupby(d["ticker"]).mean().mean()
    return (1 - m17(fc) / m17(base_fc)) * 100


if __name__ == "__main__":
    F = pd.read_parquet(SCR / "mine_features.parquet")
    fc, meta = refit(F)
    fc.to_parquet(SCR / "mine_BOTH_s42.parquet")
    a = pd.read_parquet("data/regen/gl3v_lgbm/h1a/BOTH.s42.parquet")
    m = a.merge(fc, on=["date", "ticker"], suffixes=("_a", "_m"), validate="one_to_one")
    d = np.abs(np.log(m["f_a"]) - np.log(m["f_m"]))
    print("строк автора", len(a), "моих", len(fc), "совпавших ключей", len(m), " rv совпал:", bool(np.allclose(m["rv_a"], m["rv_m"], rtol=1e-12, atol=0)))
    print("max|Δ ln f| =", float(d.max()), " строк с Δ>0:", int((d > 0).sum()), " побитно:", bool((m["f_a"].to_numpy() == m["f_m"].to_numpy()).all()))
    print("деревьев по шагам (мои):", [q["n_trees"] for q in meta], " max_tp_fit:", [q["max_tp_fit"] for q in meta])
    js = json.loads(Path("data/regen/gl3v_lgbm/h1a/BOTH.s42.json").read_text())
    print("деревьев по шагам (автор):", [q["n_trees"] for q in js["steps"]], " max_tp_fit:", [q["max_tp_fit"] for q in js["steps"]])
