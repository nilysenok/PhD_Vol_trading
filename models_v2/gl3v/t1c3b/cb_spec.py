"""T1, цикл 3B: HAR-C с основным контролем «сдвиг всего проверяемого блока C» (карточка C3B_CARD, толкование (25)).
Закрытый перечень: HAR-C (select) и контроль CB (20 сдвигов). Прежние ряды t1c3 и цикла 2 читаются, не пересчитываются."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t1c2 import c2_spec

PFX = "T1-C3B-"
H2 = (5, 22)  # h = 5 основной, h = 22 — тем же правилом, справочно
SEED = 20261127  # seed лагов контроля (объявлен в карточке до счёта)
K_DRAWS = 20  # число лагов
MARGIN = 252  # лаг из [MARGIN; n − MARGIN], n — число пригодных строк бумаги
HARC = {**c2_spec.B0, "jump": "harc"}  # то же, что t1c3.c3_spec.HARC (проверяется побитной сверкой рядов)
CTRL_SHARE = 0.5  # порог доли эффекта, объяснённой контролем: из карточки цикла 3 (разд. 4, условие 6; t1.rules.conditions), не подбирается
ITEMS = {"HARC": "select", "CB": "control"}  # суффикс id -> роль
FULL_ID = "HARC-F"
OLD = {"C-HARC-sh": "T1-C3-C-HARC-sh", "C-K6d-sh": "T1-C2-C-K6d-sh"}  # прежние версии контроля (чтение)
REFS = {"B0": "T1-C2-B0", "K0": "T1-C2-K0", "K6x0": "T1-C2-K6x0"}  # закрытый цикл 2 (чтение)
OLD_HARC = "T1-C3-HARC"  # ряд цикла 3: сверка побитно


def draw_lags(n_by_ticker: dict, seed: int = SEED, k: int = K_DRAWS, margin: int = MARGIN) -> dict:
    """{бумага: массив k различных лагов из [margin; n − margin]}; бумаги в алфавитном порядке, один Generator на всё."""
    rng = np.random.default_rng(seed)
    out = {}
    for t in sorted(n_by_ticker):
        lo, hi = margin, n_by_ticker[t] - margin
        if hi - lo + 1 < k:
            raise ValueError(f"{t}: n = {n_by_ticker[t]} — в [{lo}; {hi}] нет {k} различных лагов")
        out[t] = rng.choice(np.arange(lo, hi + 1), size=k, replace=False)
    return out
