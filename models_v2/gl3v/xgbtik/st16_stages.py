"""Ступени круга 7, лист Л2 (карточка, запись «до счёта круга 7 (Т19, Т20)»): слои уровня над рядом опоры, только h22.

Имена латиницей: T19p (пол H22-4), T19s (срез H22-5), T19sp (срез → пол H22-2) — над T12_18gp12 в каждой из одиннадцати форм (в карточке — Т19п, Т19с, Т19сп);
справки на опоре без деревьев (в выбор не входят, имена на «_0»): T19p_0, T19s_0, T19sp_0 — те же слои над T18gp_0. Слой — чистая функция ряда формы (`st16_layers`), без обучения.
Ячейка (бумага, h22, якорь) — parquet: ticker, date, tdate, rv и по каждой форме f_<форма> (прогноз после слоя) и параметры PIT pa_<форма> (κ у пола; w у среза; у Т19сп — w),
pb_<форма> (κ у Т19сп; иначе пропуск). Ключ ячейки = sha матрицы, имя слоя и источника, сетки, MINP / MINB / окна якорей, сводка ключей ячеек источника (17 бумаг, якоря 2017…Y;
параметры даты d зависят только от строк до d), список форм, sha кода слоя и ячейки. Прежние файлы пакета не меняются.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store
from .consts import CELLS
from .st16_layers import GK, GW, MINB, MINP, WIN_G, WIN_M

H = 22
FIRST = 2017
SRC, SRC0 = "T12_18gp12", "T18gp_0"
LAYERS = {"p": "S1", "s": "S2", "sp": "S3"}  # слой -> ключ `three_stages`
ST16: dict = {}
for _n, _l in LAYERS.items():
    ST16[f"T19{_n}"] = {"layer": _l, "source": SRC, "ref": False}
    ST16[f"T19{_n}_0"] = {"layer": _l, "source": SRC0, "ref": True}
CHAINS = {n: (f"T19{n}",) for n in LAYERS} | {f"{n}_0": (f"T19{n}_0",) for n in LAYERS}
ORDER = tuple(s for n in CHAINS for s in CHAINS[n])
CODE_FILES = ("st16_layers.py", "st16_stages.py", "st16_cell.py", "st14_forms.py", "st11_forms.py", "st9_forms.py", "st6_forms.py", "ocenka.py")


def register() -> None:
    """Имена ступеней круга 7 (и прежних) — в словари ТЕКУЩЕГО процесса; формы включает st14_forms.enable() в команде, ПОСЛЕ этого вызова."""
    from . import st14_stages
    st14_stages.register()
    for s, sp in ST16.items():
        consts.STAGES[s] = consts.STAGES[sp["source"]]


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def source_digest(stage: str, year: int, root: Path = CELLS):
    """Сводка ключей ячеек источника (17 бумаг, h22, якоря 2017…year); None, если хоть одна не готова."""
    parts = []
    for a in range(FIRST, year + 1):
        for t in data.TICKERS:
            pq, js = store.paths(ST16[stage]["source"], t, H, a, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(f"{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, forms: tuple, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник не готов."""
    sp = ST16[stage]
    dg = source_digest(stage, year, root)
    if dg is None:
        return None
    return {"stage": stage, "layer": sp["layer"], "source": sp["source"], "source_digest": dg, "forms": list(forms), "gk": list(GK), "gw": list(GW), "minp": MINP, "minb": MINB,
            "win_m": WIN_M, "win_g": WIN_G, "h": H}


def key(ctx: dict, stage: str, ticker: str, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix (sha матрицы), code, forms. None — источник не готов."""
    sp = spec(stage, ctx["forms"], year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], "-", code, sp, ticker, H, year)


def make_ctx(forms: tuple) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "forms": tuple(forms)}
