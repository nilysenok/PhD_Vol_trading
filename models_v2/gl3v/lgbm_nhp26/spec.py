"""В33-P26: константы, пути, имена версий. Строки 05.01–03.02.2026 итоговых версий LightGBM; по ним ничего не отбирается (Л-031, Л-040)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # входы только чтением
HARJ = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2")  # только чтение
REG = REPO / "data/regen/gl3v_lgbm"
OUT = REG / "nh/p26"
DOC = REPO / "docs/plany/lgbm/nh/p26"

LIMIT = pd.Timestamp("2026-02-03")  # последняя разрешённая дата: прогноза, цели, любой строки
UNTIL = LIMIT + pd.Timedelta(days=1)  # граница предиката чтения: date < UNTIL
FWD_FROM = pd.Timestamp("2026-03-02")  # отложенная выборка — не читается никогда
Y_FULL = tuple(range(2017, 2026))
Y_PERIOD = Y_FULL + (2026,)
HORIZONS = (1, 5, 22)
TOL = 1e-12  # сверка части 2017–2025 с рядом ворот, |Δ ln F|
TOL_M17 = 6e-7  # М17 2017–2025 = записанному воротами (шесть знаков)

# версии: ключ → (имя, горизонт, ряд ворот относительно REG, М17 full чтения А из ворот)
VERSIONS = {
    "h1": ("H1-N.OBA.P", 1, "nh/h1/H1-N.OBA.P.series.parquet", 0.359757),
    "h5": ("H5-NHS.DS", 5, "nh/sloj/H5-NHS.DS.full.series.parquet", 0.625507),
    "h22": ("H22-NHS.DS", 22, "nh/sloj/H22-NHS.DS.full.series.parquet", 0.848841),
    "h22k": ("H22-NHS.DS+K1", 22, "nh/sloj/H22-NHS.DS.full.series.parquet", 0.823033),
}
# HAR-J K14 по записке: М17 2017–2025 и 2017 — 03.02.2026 (сверяются пересчётом из рядов)
HARJ_NAME = "HARJ_K14.L6250.J5-6-8-10-12.W62.U125"
HARJ_NOTE = {1: (0.482459, 0.483852), 5: (0.729579, 0.728382), 22: (0.901400, 0.901050)}
HARJ_JF = {1: 0.608453, 5: 0.602030, 22: 0.738240}  # январь–февраль 2026 по README ryady_2026


class Refusal(Exception):
    """Отказ до или во время счёта: дата позже предела, повтор, расхождение с воротами."""


RUNS = {1: ("h1",), 5: ("h5",), 22: ("h22", "h22k")}  # `--run --h N` считает версии горизонта


def paths(hz: int) -> dict:
    """Файлы запуска горизонта: замок (одноразовый), запись об отказе, ряд (длинный: столбец `versiya`), результат, лог."""
    return {"lock": OUT / f"P26_STARTED.h{hz}.lock", "abort": OUT / f"P26_ABORT.h{hz}.txt", "series": OUT / f"P26_h{hz}.series.parquet",
            "res_md": DOC / f"P26_REZULTAT.h{hz}.md", "res_json": OUT / f"P26_h{hz}.json", "log": OUT / f"P26_h{hz}.log"}
