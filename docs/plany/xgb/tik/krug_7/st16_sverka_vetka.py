"""Сверка перенесённых слоёв с кодом ветки `gl3-v-lgbm` (`models_v2/gl3v/lgbm_h22a/{layers,anchors}.py`, читается через `git show`, ветка не переключается): побитно на случайных данных.

Запуск из корня копии:  python3 docs/plany/xgb/tik/krug_7/st16_sverka_vetka.py
Данные — только синтетика (рядов проекта не читает). Код ветки загружается из временной папки и в репозиторий не попадает.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from models_v2.gl3v.xgbtik import st16_layers as mine  # noqa: E402

BR = "gl3-v-lgbm"


def load(name: str, tmp: Path):
    src = subprocess.run(["git", "show", f"{BR}:models_v2/gl3v/lgbm_h22a/{name}.py"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    p = tmp / f"vetka_{name}.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location(f"vetka_{name}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def synthetic(seed: int, nt: int = 14, nd: int = 700) -> tuple:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-05", periods=nd)
    P = pd.DataFrame({"date": np.repeat(dates, nt), "ticker": np.tile([f"T{i:02d}" for i in range(nt)], nd), "rv": np.exp(rng.normal(-8, 0.6, nd * nt) + np.repeat(np.sin(np.arange(nd) / 40), nt))})
    P = P.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = P.groupby("ticker", sort=False)
    P["tp"], P["y"] = g["date"].shift(-22), g["rv"].shift(-22)
    return P.dropna().reset_index(drop=True), P


def main() -> int:
    bad = []
    with tempfile.TemporaryDirectory() as td:
        ly, an = load("layers", Path(td)), load("anchors", Path(td))
        for seed in (1, 2, 3):
            K, full = synthetic(seed)
            A, B = an.roll_anchors(full[["date", "ticker", "rv"]]), mine.roll_anchors(full[["date", "ticker", "rv"]])
            if not (A[["am", "ag"]].to_numpy().tobytes() == B[["am", "ag"]].to_numpy().tobytes()):
                bad.append(f"якоря seed {seed}")
            Ai = A.set_index(["ticker", "date"])
            idx = pd.MultiIndex.from_frame(K[["ticker", "date"]])
            la, g = np.log(Ai["am"].reindex(idx).to_numpy()), Ai["ag"].reindex(idx).to_numpy()
            rng = np.random.default_rng(seed + 10)
            f = K["y"].to_numpy() * np.exp(rng.normal(-0.3, 0.3, len(K)))
            d, tp = K["date"].to_numpy("datetime64[ns]"), K["tp"].to_numpy("datetime64[ns]")
            r1 = ly.three_stages(ly.Pairs(d, tp, K["y"].to_numpy()), ly.Dates(d), f, la, g)
            r2 = mine.three_stages(mine.Pairs(d, tp, K["y"].to_numpy()), mine.Dates(d), f, la, g)
            for k in r1:
                if np.asarray(r1[k], float).tobytes() != np.asarray(r2[k], float).tobytes():
                    bad.append(f"{k} seed {seed}")
            act = {k: float((np.asarray(r2[k]) != 0).mean()) for k in ("k1", "w2", "k3")}
            print(f"seed {seed}: строк {len(K)}, доля строк с ненулевым параметром {act}")
    print("сверка: совпало" if not bad else f"сверка: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
