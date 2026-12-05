"""Пробные обучения листа: один файл на (вариант, зерно, год): `.npy` — сырой ln-прогноз теста шага, `.json` — метрики и метаданные. Готовое не пересчитывается (возобновление).

Запуск (≤ 10 минут на команду, `n_jobs` = 1):
  python3 -W ignore -m models_v2.gl3v.lgbm_irao.runs --data-root R --variants A,B,C --seeds 42 --years 2020 [--budget 500]
Только dev: панель `lgbm_h22n.panel` (≤ 2021-12-31). Каталог результатов — `data/regen/gl3v_lgbm/irao/probe/`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22t import rjady
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.lgbm_irao import variants as V

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/regen/gl3v_lgbm/irao/probe"


def stem(variant: str, seed: int, Y: int) -> str:
    return f"{variant.replace(':', '_')}.s{seed}.y{Y}"


def have(variant: str, seed: int, Y: int, out: Path = OUT) -> bool:
    return (out / (stem(variant, seed, Y) + ".json")).exists()


def one(w: tuple, variant: str, seed: int, Y: int, out: Path = OUT) -> dict:
    """Обучает шаг (Y, seed) с вариантом `variant` (префикс `M:` — монотонность), пишет файлы, возвращает метаданные."""
    pr, X, y, cols, excl = w
    fit, _, test = P.split(pr, Y)
    base = variant.split(":", 1)[-1]
    drop, w0 = V.rows_of(base, pr, X, y, cols, excl, fit)
    feat = [j for j, c in enumerate(cols) if c in data.OWN_FEATURES] if variant.startswith("O:") else None  # O: — только 23 собственных признака (без внешних)
    r = P.fit_model(pr, X, y, cols, Y, seed, drop=drop, w0=w0, mono=variant.startswith("M:"), feat=feat)
    m04 = P.mask_0204(pr, r["test"])
    meta = {"variant": variant, "seed": seed, "year": Y, "n_fit": int(len(r["use"])), "n_drop": 0 if drop is None else int(len(drop)), "n_w0": 0 if w0 is None else int(len(w0)),
            "n_trees": r["n_trees"], "m17_year": P.m17(pr, r["test"], r["raw"]), "m17_0204": P.m17(pr, r["test"], r["raw"], m04),
            "bias_0204": float(np.mean(r["raw"][m04] - y[r["test"]][m04])), "wall_s": r["wall_s"], "max_tp_fit": str(pr.loc[r["use"], "tp"].max().date())}
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / (stem(variant, seed, Y) + ".npy"), r["raw"])
    (out / (stem(variant, seed, Y) + ".json")).write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--years", default="2020")
    ap.add_argument("--budget", type=float, default=500.0)
    a = ap.parse_args()
    t0, w = time.time(), rjady.world(a.data_root)
    for v in a.variants.split(","):
        for s in map(int, a.seeds.split(",")):
            for Y in map(int, a.years.split(",")):
                if have(v, s, Y):
                    continue
                if time.time() - t0 > a.budget:
                    print("бюджет исчерпан; повторить команду", flush=True)
                    return
                m = one(w, v, s, Y)
                print(f"{v} s{s} y{Y}: деревьев {m['n_trees']}, M17 года {m['m17_year']:.5f}, 2020-02…04 {m['m17_0204']:.5f}, {m['wall_s']} с", flush=True)
    print("готово")


if __name__ == "__main__":
    main()
