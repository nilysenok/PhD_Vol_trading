"""HARJ-K5: решётка круга 5 (карточка `docs/plany/harj/LESTNICA_KRUG5.md`, записана до счёта): корневая форма × скользящее окно {5, 6, 7 лет} × окна компонент {пересекающиеся, непересекающиеся}
× скачков {5, 1} = 12 новых клеток (id `K5.*`). Множество выбора — 28 клеток корневой решётки кругов 3–5: 16 клеток круга 4 (две из них — круга 3) и эти 12.
Движок — `harj_k3.k3_dvizhok` (корень, окно и непересекающиеся окна задаются полями `St`); чужие файлы не правятся. Здесь — только состав клеток, пути и хэши."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.harj_k3 import k3_spec as S3
from models_v2.gl3v.harj_k4 import k4_spec as S4

ROOT = S3.ROOT
PKG = Path(__file__).parent
CARD = ROOT / "docs/plany/harj/LESTNICA_KRUG5.md"
DOCS = ROOT / "docs/plany/harj/K5"
OUT = ROOT / "data/regen/gl3v/HARJ/K5"
REGISTRY = None  # None — боевой реестр этой копии; тесты подменяют путь
TEAM, CYCLE, PFX, ATTEMPT = "HARJ", "K5", "K5", 5
TICKERS, HORIZONS, TARGET, CORRIDOR, GOAL_2019 = S3.TICKERS, S3.HORIZONS, S3.TARGET, S3.CORRIDOR, S3.GOAL_2019
DEV_YEARS, FULL_YEARS, N_MIN, LAST_DATE = S3.DEV_YEARS, S3.FULL_YEARS, S3.N_MIN, S3.LAST_DATE
PRIOR_VIEWS = 111  # просмотров full кругов 1–4: 16 + 14 + 39 + 42
WINDOWS = (5, 6, 7)
JUMPS = (5, 1)


class St5(S3.St):
    """Клетка круга 5: те же поля, что у ступени круга 3; id — `K5.<имя>`."""

    @property
    def id(self) -> str:
        return f"{PFX}.{self.n}"


def build_cell(nj: int, window: int | None, nov: bool) -> St5:
    """Клетка по осям (скачков, окно оценки, непересекающиеся окна); форма всегда корневая. Окно 4 года и расширяющееся — для контроля воспроизведения рядов круга 4."""
    what = f"корень, {nj} скачк., " + (f"окно {window} г." if window else "расширяющееся") + (", непересекающиеся окна" if nov else ", пересекающиеся окна")
    return St5(S4.cell_name(nj, window, nov), what, form="sqrt", nj=nj, nov=nov, window=window)


NEW = tuple(build_cell(nj, w, nov) for nj in JUMPS for nov in (False, True) for w in WINDOWS)
PAIRS = tuple((s, h) for s in NEW for h in HORIZONS)
PRIOR = S4.GRID  # 16 клеток кругов 3–4 (готовые ряды)
LATTICE = PRIOR + NEW  # 28 клеток корневой решётки
BY_ID = {s.id: s for s in LATTICE}
K3_OTHER = S4.K3_OTHER  # остальные ступени круга 3 (в таблице строками «круг 3»)


def is_k5(st) -> bool:
    return st.id.startswith(PFX + ".")


def series_path(st, h: int, window: str) -> Path:
    return OUT / f"{st.id}.h{h}.{window}.parquet" if is_k5(st) else S4.series_path(st, h, window)


def info_path(st, h: int, window: str) -> Path:
    return OUT / f"{st.id}.h{h}.{window}.info.json" if is_k5(st) else S4.info_path(st, h, window)


def tie(st) -> tuple:
    """Порядок предпочтений при равном R (карточка круга 5, разд. 4): меньше параметров на тикер, затем более длинное окно (расширяющееся — самое длинное), затем пересекающиеся окна."""
    return (st.param, -(st.window or 10_000), st.nov)


def code_files() -> list:
    """Счётный код: клетки и правило выбора круга 5, клетки круга 4 и круга 3, движок круга 3; команды, регистрация и таблицы в хэш не входят."""
    return [PKG / "k5_spec.py", PKG / "k5_vybor.py", S4.PKG / "k4_spec.py", S3.PKG / "k3_spec.py", S3.PKG / "k3_dvizhok.py"]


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
