"""HARJ-ITOG2: пакет базовой HAR-J K11.Jl15 (решение владельца 04.12.2026; круг 11 «подводки», `docs/plany/harj/ZHURNAL.md`, «Блок 4»): константы, пути, мера близости D. Счёт — в соседних файлах `i2_*.py`.
Движок `harj_pod` и пакет-образец `harj_itog` только импортируются (не правятся): определения М17, бутстрапа и усреднений берутся оттуда, обобщённые на степень формы λ (F = ŷ^(1/λ))."""
from __future__ import annotations

import json
import os
from pathlib import Path

from models_v2.gl3v.harj_pod import pd_metr as PM, pd_spec as P

ROOT = P.ROOT
PKG = Path(__file__).parent
DOCS = ROOT / "docs/plany/harj/ITOG2"
RYADY = DOCS / "ryady"


def shown(path) -> str:
    """Путь для текстов и `VERSIYA.json` пакета: от корня репозитория, если каталог внутри него (абсолютный и относительный — от корня или от текущего каталога — дают одну строку), иначе абсолютный."""
    q = Path(os.path.abspath(path))
    for r in (ROOT, ROOT.resolve()):
        try:
            return q.relative_to(r).as_posix()
        except ValueError:
            continue
    return q.as_posix()

OUT = ROOT / "data/regen/gl3v/HARJ/ITOG2"
ITOG_DOCS = ROOT / "docs/plany/harj/ITOG"  # образец: числа базовой, формулы 2.6 и точных версий берутся оттуда, не пересчитываются
KRUG = 11
SEL_ID = "K11.Jl15"
HORIZONS, TICKERS = P.HORIZONS, P.TICKERS
FULL_GOAL, TEST_GOAL, BANDS = P.FULL_GOAL, P.TEST_GOAL, P.BANDS
YEARS = tuple(range(2017, 2026))
TEST_YEAR, VAL_YEAR = P.TEST_YEAR, P.VAL_YEAR
CORRIDOR = {h: (0.95 * FULL_GOAL[h], 1.05 * FULL_GOAL[h]) for h in HORIZONS}  # ±5 % цели (первая планка)
CORRIDOR_2019 = {h: (0.95 * TEST_GOAL[h], 1.05 * TEST_GOAL[h]) for h in HORIZONS}
BOOT_H, BOOT_SEED, BOOT_B = 22, 2811, 9999  # как в образце: блок 44 (`mean_block(22)`), seed 2811, B = 9999
TOL = 1e-12  # ряды и числа совпадают с `POD/K11` до 1e-12
STATUS = "# статус: разработка; базовая HAR-J K11.Jl15 (решение владельца 04.12.2026; dev — цель ≤ 31.12.2021; full — 2017–2025 по дате прогноза); отложенная выборка (с 02.03.2026) не открывалась; тест 2019 — отдельный прогон"
FILTERS = ("с фильтром", "без фильтра")  # две строки устойчивости: «без фильтра» — вариант А (замена только ŷ ≤ 0 и не конечных)


def cell() -> P.Cell:
    return next(c for c in P.read_cells(KRUG) if c.id == SEL_ID)


def pod_docs() -> Path:
    return P.docs(KRUG)


def pod_series(h: int, scope: str) -> Path:
    return P.out(KRUG) / f"{SEL_ID}.h{h}.{scope}.parquet"


def pod_test(h: int) -> Path:
    return P.out(KRUG) / f"{SEL_ID}.T2019_h{h}.parquet"


def test_out(h: int) -> Path:
    return OUT / f"{SEL_ID}.T2019_h{h}.parquet"


def deviations(full: dict, test: dict) -> dict:
    """{('F', h) | ('T', h): отклонение, %} — шесть чисел (функция движка)."""
    return PM.deviations(full, test)


def dist(full: dict, test: dict) -> float:
    """D — наибольшее по модулю из ШЕСТИ отклонений (три full и три теста 2019)."""
    return PM.dist(full, test)


def band(d: float) -> int:
    return PM.band(d)


def stupeni_row() -> dict:
    import pandas as pd  # noqa: PLC0415

    d = pd.read_csv(pod_docs() / "STUPENI.csv")
    return d[d["id"] == SEL_ID].iloc[0].to_dict()


def schet() -> dict:
    return json.loads((P.DOCS_BASE / "SCHET.json").read_text(encoding="utf-8"))
