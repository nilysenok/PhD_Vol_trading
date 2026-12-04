"""Сверка своей КЛ1 (vr_lib.kl1) с функцией проекта `kal.pit.factor` (чистый numpy, без чтения панели): один ряд (узел 6, зерно 42) и печатный ряд.
t⁺ — свой (vr_lib.tp_panel), панель проекта `data.load` не вызывается (в ней строки 2026)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
import vr_lib as V  # noqa: E402
from models_v2.gl3v.kal import pit  # noqa: E402

tp = V.tp_panel()
for node in (0, 6):
    fr = V.seed_frames(node)[0]
    m = fr.merge(tp, on=["date", "ticker"], how="left")
    c_proj = pit.factor(m[["date", "ticker", "rv", "f", "tp"]], "KL1")
    c_mine = (V.kl1(fr, tp)["f"] / fr["f"]).to_numpy()
    d = np.abs(c_proj - c_mine)
    print(f"узел {node}: строк {len(fr)}; макс |c_проект − c_моё| = {d.max():.3e}; c мин/макс {c_mine.min():.4f}/{c_mine.max():.4f}; число различных c {len(np.unique(c_mine))}")
