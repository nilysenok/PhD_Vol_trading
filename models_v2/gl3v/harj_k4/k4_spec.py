"""HARJ-K4: решётка круга 4 (карточка `docs/plany/harj/LESTNICA_KRUG4.md`, записана и закоммичена до счёта): корневая форма × окно оценки {расширяющееся, 2, 3, 4 года} × окна компонент
{пересекающиеся, непересекающиеся} × скачков {5, 1} = 16 клеток; 14 новых (id `K4.*`) и две готовые клетки круга 3 (`K3.S3k`, `K3.S3k1`; не пересчитываются, воспроизводятся контролем).
Движок — `harj_k3.k3_dvizhok` (корень, скользящее окно и непересекающиеся окна задаются полями `St`; обёртка не нужна, чужие файлы не правятся). Здесь — только состав клеток, пути и хэши."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.harj_k3 import k3_spec as S3

ROOT = S3.ROOT
PKG = Path(__file__).parent
CARD = ROOT / "docs/plany/harj/LESTNICA_KRUG4.md"
DOCS = ROOT / "docs/plany/harj/K4"
DEFEKT = ROOT / "docs/plany/harj/DEFEKT"
OUT = ROOT / "data/regen/gl3v/HARJ/K4"
REGISTRY = None  # None — боевой реестр этой копии; тесты подменяют путь
TEAM, CYCLE, PFX, ATTEMPT = "HARJ", "K4", "K4", 4
TICKERS, HORIZONS, TARGET, CORRIDOR, GOAL_2019 = S3.TICKERS, S3.HORIZONS, S3.TARGET, S3.CORRIDOR, S3.GOAL_2019
DEV_YEARS, FULL_YEARS, N_MIN, LAST_DATE = S3.DEV_YEARS, S3.FULL_YEARS, S3.N_MIN, S3.LAST_DATE
PRIOR_VIEWS = 69  # просмотров full кругов 1–3: 16 + 14 + 39
WINDOWS = (None, 2, 3, 4)
JUMPS = (5, 1)


class St4(S3.St):
    """Клетка круга 4: те же поля, что у ступени круга 3; id — `K4.<имя>`."""

    @property
    def id(self) -> str:
        return f"{PFX}.{self.n}"


def cell_name(nj: int, window: int | None, nov: bool) -> str:
    return f"k{nj}" + ("-N" if nov else "") + (f"-W{window}" if window else "")


def build_cell(nj: int, window: int | None, nov: bool) -> St4:
    """Клетка решётки по осям (скачков, окно оценки, непересекающиеся окна); форма всегда корневая."""
    what = f"корень, {nj} скачк., " + (f"окно {window} г." if window else "расширяющееся") + (", непересекающиеся окна" if nov else ", пересекающиеся окна")
    return St4(cell_name(nj, window, nov), what, form="sqrt", nj=nj, nov=nov, window=window)


def _cell(nj: int, window: int | None, nov: bool):
    if window is None and not nov:  # готовая клетка круга 3
        return S3.BY_N["S3k" if nj == 5 else "S3k1"]
    return build_cell(nj, window, nov)


GRID = tuple(_cell(nj, w, nov) for nj in JUMPS for nov in (False, True) for w in WINDOWS)
NEW = tuple(s for s in GRID if s.id.startswith(PFX + "."))
PAIRS = tuple((s, h) for s in NEW for h in HORIZONS)
BY_ID = {s.id: s for s in GRID}
K3_OTHER = tuple(s for s in S3.CANDS if s.id not in BY_ID)  # остальные ступени круга 3 (в таблице строками «круг 3»)


def k3_table(name: str) -> Path:
    """Таблица круга 3 (`DEV.csv`, `FULL.csv`, `STUPENI.csv`) — только чтение."""
    return S3.DOCS / name


def is_k4(st) -> bool:
    return st.id.startswith(PFX + ".")


def series_path(st, h: int, window: str) -> Path:
    return OUT / f"{st.id}.h{h}.{window}.parquet" if is_k4(st) else S3.series_path(st, h, window)


def info_path(st, h: int, window: str) -> Path:
    return OUT / f"{st.id}.h{h}.{window}.info.json" if is_k4(st) else S3.info_path(st, h, window)


def code_files() -> list:
    """Счётный код: клетки и правило выбора круга 4 и движок круга 3 (спецификации, движок); команды, регистрация и таблицы в хэш не входят."""
    return [PKG / "k4_spec.py", PKG / "k4_vybor.py", S3.PKG / "k3_spec.py", S3.PKG / "k3_dvizhok.py"]


def code_sha() -> str:
    h = hashlib.sha256()
    for p in code_files():
        h.update(p.name.encode() + b":" + p.read_bytes())
    return h.hexdigest()


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def params_sha(st, h: int) -> str:
    return hashlib.sha256(json.dumps({"id": st.id, "h": h, "fields": list(st.fields), "per_ticker": True, "n_min": N_MIN}, sort_keys=True).encode()).hexdigest()


def inputs_sha() -> str:
    return S3.inputs_sha()
