"""HARJ-OKNO2: константы и клетки окон (карточка `docs/plany/harj/OKNO2/KARTOCHKA.md`, закоммичена до счёта). Спецификация новой базовой K14.L6250.J5-6-8-10-12.W62.U125 без изменений
(степень 0,625; J_t и лаги 5, 6, 8, 10, 12; порог фильтра 1,25); меняется только окно оценки в месяцах. Движок клетки — `harj_centr.ct_dvizhok` (не правится); порог 100 пар — подменой `pd_spec.N_MIN` на время вызова."""
from __future__ import annotations

import hashlib
from pathlib import Path

from models_v2.gl3v.harj_centr import ct_spec as CS
from models_v2.gl3v.harj_gl3 import g3_konst as K
from models_v2.gl3v.harj_okno import ok_spec as OS

ROOT = CS.ROOT
PKG = Path(__file__).parent
DOCS = ROOT / "docs/plany/harj/OKNO2"
OUT = ROOT / "data/regen/gl3v/HARJ/OKNO2"
K14 = ROOT / "docs/plany/harj/CENTR/K14"
K14_OUT = ROOT / "data/regen/gl3v/HARJ/CENTR/K14"
CENTR_SCHET = ROOT / "docs/plany/harj/CENTR/SCHET.json"
HORIZONS, YEARS, LIMIT = K.HORIZONS, K.YEARS, K.LIMIT  # (1, 5, 22); 2017–2025; 03.02.2026
YEARS_B = YEARS + (K.YEAR_2026,)
N_MIN_OKNO = OS.N_MIN_OKNO  # 100 пар (отступление карточки, как в блоке 7)
BASE_CELL = "K14.L6250.J5-6-8-10-12.W62.U125"
BASE = "O2.W62"
RAS = "O2.RAS"
WINDOWS = (("O2.W12", 12, "1 год"), ("O2.W18", 18, "1,5 года"), ("O2.W24", 24, "2 года"), ("O2.W36", 36, "3 года"), ("O2.W48", 48, "4 года"), (BASE, 62, "62 мес."), (RAS, None, "расширяющееся"))
IDS = tuple(w[0] for w in WINDOWS)
SHORT = IDS[:3]  # окна 1; 1,5; 2 года (ожидания карточки)
STATUS = "# статус: справочный счёт (не отбор); разработка; данные до 03.02.2026; отложенная выборка не открывалась; базовая K14.L6250.J5-6-8-10-12.W62.U125 не заменяется"


class KlRas(CS.Kl):
    """Клетка с расширяющимся окном: `okno_let = None` (движок берёт обучение с начала данных)."""

    @property
    def okno_let(self):
        return None


def cell_of(wid: str) -> CS.Kl:
    """Клетка окна: базовая K14 с заменой окна (месяцы; None — расширяющееся)."""
    w = next((x for x in WINDOWS if x[0] == wid), None)
    if w is None:
        raise KeyError(f"окно {wid!r} не из карточки")
    forma, lagi, _, k_up = CS.key_of_id(BASE_CELL)
    if w[1] is None:
        return KlRas(wid, forma, lagi, 0, k_up)
    return CS.Kl(wid, forma, lagi, w[1], k_up)


def label(wid: str) -> str:
    return next(x[2] for x in WINDOWS if x[0] == wid)


def series_path(wid: str, h: int, kind: str):
    """kind: full | y2026 | test | test_info (.json границ обучения)."""
    name = {"full": f"{wid}.h{h}.full.parquet", "y2026": f"{wid}.h{h}.y2026.parquet", "test": f"{wid}.T2019_h{h}.parquet", "test_info": f"{wid}.T2019_h{h}.info.json"}[kind]
    return OUT / name


def sha_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_sha() -> str:
    hh = hashlib.sha256()
    for p in sorted(PKG.glob("o2_*.py")):
        hh.update(p.name.encode() + b":" + p.read_bytes())
    return hh.hexdigest()
