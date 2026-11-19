"""W15-LB (вариант 06 Ж-300), кадр прохода над выпущенным W9-U1n (карточка `docs/otchety/harj_struct/W15/LB/CARD.md`, разд. 1–6; отличие — `W15/LB/DIFF.md`).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Колонка rv W9-U1n не читается; реальная RV есть только в кадре `wk_walk.load` (rck) и в синтетике сразу заменяется NaN.
- Опора F⁰ — выпущенный W9-U1n (`W9_PATH`, sha `W9_SHA`; колонки d, t_plus, F). Не меняется и не пересчитывается. S-RCK — справочно (FR).
- Состояние z — склад K `wk-1` (z1, z2, z3 дня d; `D["Z"]["main"]`), то же, что у поправки W9.
- Маска LB (`mask_lb`) = маска W9 (`masks["main"]`: 2022-04-29, нет z1). Одна маска у всех строк LB.
API: `W9_PATH`, `W9_SHA`, `WKD_SHA`; `load_w9(D, check=True)`, `load(check=True) -> dict`.
Запуск: модуль без CLI (rc 2)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_walk as WK

W9_PATH = WKD.ROOT / "data/regen/harj_struct/W9/X/W9-U1n.parquet"
W9_SHA = "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313"
WKD_SHA = "d377b46b168f986cecde321e186ef94622db3cb7119840621d7e678f1b5e9ae3"


def _same_pairs(f: pd.DataFrame, D: dict) -> bool:
    return len(f) == len(D["d"]) and np.array_equal(f["d"].to_numpy("datetime64[ns]"), D["d"]) and np.array_equal(f["t_plus"].to_numpy("datetime64[ns]"), D["tp"])


def load_w9(D: dict, check: bool = True) -> np.ndarray:
    """F W9-U1n (колонки d, t_plus, F; rv не читается); отказ при чужом sha, датах ≠ rck, F ≤ 0 или не конечен."""
    if check and WFD.sha_file(W9_PATH) != W9_SHA:
        raise SystemExit("W9-U1n: sha256 ≠ зафиксированному — отказ")
    w = pd.read_parquet(W9_PATH, columns=["d", "t_plus", "F"])
    if not _same_pairs(w, D):
        raise SystemExit("W9-U1n: d, t_plus ≠ rck побитно — отказ")
    F = w["F"].to_numpy(float)
    if not (np.isfinite(F).all() and (F > 0).all()):
        raise SystemExit("W9-U1n: F не конечен или ≤ 0 — отказ (подстановок нет, Д4)")
    return F


def load(check: bool = True) -> dict:
    """Кадр прохода над W9: F0 := W9-U1n, FR — S-RCK (справочно), z — склад K, маска LB = маска W9."""
    if not WKD.OUT.exists():
        raise SystemExit("нет склада %s (W3-K) — отказ" % WKD.OUT)
    if check and WFD.sha_file(WKD.OUT) != WKD_SHA:
        raise SystemExit("склад K: sha256 ≠ зафиксированному — отказ")
    D = WK.load(check=check, st=WKD.load(WKD.OUT))
    return dict(D, F0=load_w9(D, check), FR=D["F0"], mask_lb=D["masks"]["main"].copy())


if __name__ == "__main__":       # модуль без CLI: запуск — отказ с rc 2, а не молчаливый rc 0 (№ 187)
    print(__doc__)
    sys.exit(2)
