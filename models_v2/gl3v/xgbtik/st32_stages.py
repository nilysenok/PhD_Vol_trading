"""Ступени круга 10, лист К10-Л2 (карточка К10 п. 3, запись «до счёта» 07.12.2026): прежние конструкции деревьев на опорах круга 10; o — имя опоры (`st32_opora.OPORY`: 12 опор l{0,s,p}{62,e}{k,g} и `st`).

  T27o_0             опора без деревьев (h 1, 5, 22; все 13 опор);
  T27o12_5 → T12_27o12      деревья своей бумаги (как T12_25x12 / T12_26sz12: сетка Т5, кривые по n ∈ NS, 12 собственных признаков + w0, m0, j0…j12, общий выбор `pick_multi`; h 1, 5, 22);
  T27ov100_5 → T12_27ov100  общие деревья 17 бумаг (ω = 1, точка 32; h 1, 5, 22);
  T27ou25            опора + 0,25 поправки деревьев своей бумаги на основе T12_27o12 (h 5, 22).
Связь — как в круге 8: квадрат ошибки ln(RV + EPS), base_margin = `opora` ряда (ln f), без сдвига; строки без опоры в обучение и валидацию не входят; бумага без обучающих строк настройки — опора без деревьев.
Ячейки считает код круга 9 (`st29_cell`, `st29_group`): `register()` добавляет ступени круга 10 в его реестр `ST29` (связь "l" — не q, метка ln(RV + EPS), RV = 0 не отсеивается) и снимается `unregister()`.
Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода, параметры ступени, В ТОМ ЧИСЛЕ sha файла ряда опоры ЭТОЙ опоры (подмена ряда — промах кэша).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, st14_stages, st20_stages, st32_opora as O, store
from .consts import CELLS, HORIZONS, NS
from .st2_stages import SETKA_T5
from .st6_stages import gains_digest
from .st25_k14 import JCOLS

FIRST = 2017
POINT = st20_stages.POINT
W_U = 0.25
LINK = "l"
N_TREE_COLS = st14_stages.K_SEL + len(st14_stages.TREE_EXTRA) + len(JCOLS)
ST32: dict = {}
CHAINS: dict = {}
for _o in O.OPORY:
    ST32[f"T27{_o}_0"] = {"kind": "zero", "o": _o, "source": None, "hs": HORIZONS}
    ST32[f"T27{_o}12_5"] = {"kind": "tune", "o": _o, "source": None, "hs": HORIZONS}
    ST32[f"T12_27{_o}12"] = {"kind": "multi", "o": _o, "source": f"T27{_o}12_5", "hs": HORIZONS}
    ST32[f"T27{_o}v100_5"] = {"kind": "gtune", "o": _o, "source": None, "hs": HORIZONS}
    ST32[f"T12_27{_o}v100"] = {"kind": "gmulti", "o": _o, "source": f"T27{_o}v100_5", "hs": HORIZONS}
    ST32[f"T27{_o}u25"] = {"kind": "u", "o": _o, "source": f"T12_27{_o}12", "hs": (5, 22)}
    CHAINS[f"{_o}0"] = (f"T27{_o}_0",)
    CHAINS[f"{_o}12"] = (f"T27{_o}12_5", f"T12_27{_o}12")
    CHAINS[f"{_o}v"] = (f"T27{_o}v100_5", f"T12_27{_o}v100")
    CHAINS[f"{_o}u"] = (f"T27{_o}u25",)
CODE_FILES = ("st32_stages.py", "st32_opora.py", "st32_cell.py", "st29_cell.py", "st29_group.py", "st14_stages.py", "st20_stages.py", "st15_cell.py", "st7_cell.py", "st2_cell.py", "st6_pick.py", "st6_ostatki.py",
              "st6_stages.py", "st12_har.py", "st10_har.py", "st25_k14.py", "st27_cell.py")


def stages_of_opora(o: str, trees: bool = True) -> list:
    """Ступени опоры o в порядке счёта: T27o_0, затем (trees) общие деревья, деревья своей бумаги, 0,25 поправки."""
    return [s for c in ([f"{o}0"] + ([f"{o}v", f"{o}12", f"{o}u"] if trees else [])) for s in CHAINS[c]]


def register() -> None:
    """Имена ступеней К10-Л2 (и круга 9, круга 8, прежних) — в словари ТЕКУЩЕГО процесса; формы включает st14_forms ПОСЛЕ этого вызова."""
    from . import st29_stages as S29
    S29.register()
    for st, sp in ST32.items():
        S29.ST29[st] = {"kind": sp["kind"], "s": sp["o"], "z": LINK, "source": sp["source"], "hs": sp["hs"]}
        consts.STAGES[st] = ("P20", False, None)


def unregister() -> None:
    """Убирает ступени К10-Л2 из реестров круга 9 и пакета (тесты восстанавливают общие реестры)."""
    from . import st29_stages as S29
    for st in ST32:
        S29.ST29.pop(st, None)
        consts.STAGES.pop(st, None)


def opora_of(stage: str) -> str:
    return ST32[stage]["o"]


def cols_for(stage: str, h: int, year: int, all_cols: list, root: Path = CELLS) -> list:
    """Входы деревьев якоря year: 12 собственных (якорь 2017 — все 23) + w0, m0 (правило T18gp12) + j0, j5, j6, j8, j10, j12; у `T27o_0` — пусто."""
    if ST32[stage]["kind"] == "zero":
        return []
    bad = [c for c in JCOLS if c in all_cols]
    if bad:
        raise ValueError(f"имена {bad} уже есть среди признаков матрицы")
    return st14_stages.cols_for("T18gp12_5", h, year, all_cols, root) + list(JCOLS)


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def spec(stage: str, ctx: dict, ticker: str, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если вход (total_gain, ячейки источника) не готов."""
    sp, o = ST32[stage], opora_of(stage)
    out = {"stage": stage, "kind": sp["kind"], "opora": o, "opora_sha": ctx["opora"][f"{o}_h{h}"], "link": LINK, "base_score": 0.0, "objective": "reg:squarederror (метка ln(RV + EPS))",
           "base_margin": "opora строки из ряда опоры (ln f), без сдвига; один ряд на обучении, валидации и прогнозе", "no_opora": "строки без опоры не входят в обучение и валидацию",
           "no_train": "бумага без обучающих строк настройки — опора без деревьев, вне общего выбора", "test_rows": "все строки года прогноза с опорой, в том числе без цели (конец декабря 2025)"}
    if sp["kind"] == "zero":
        return out
    if sp["kind"] == "u":
        pq, js = store.paths(sp["source"], ticker, h, year, root)
        if not (pq.exists() and js.exists()):
            return None
        return {**out, "w": W_U, "source": sp["source"], "source_key": json.loads(js.read_text()).get("key"), "retrain": "деревья источника в точке его json переобучены с той же опорой"}
    gd = gains_digest(h, year, root) if year > FIRST else None
    if year > FIRST and gd is None:
        return None
    out.update(cols=cols_for(stage, h, year, ctx["cols"], root), gains_digest=gd, k_sel=st14_stages.K_SEL, source=sp["source"], source_digest="own")
    if sp["kind"] in ("tune", "multi"):
        out.update(grid="K34")
    else:
        out.update(omega=1.0, point=POINT, ns=list(NS), pool=list(data.TICKERS), pool_rows="цель строки раньше первого дня года модели")
    if sp["source"]:
        dg = st20_stages.digest(sp["source"], h, range(FIRST, year + 1), root)
        if dg is None:
            return None
        out["source_digest"] = dg
    return out


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid, code, cols (234), opora ({«lp62g_h5»: sha файла ряда}). None — вход не готов."""
    sp = spec(stage, ctx, ticker, h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list, names) -> dict:
    """Контекст ключей; sha файлов рядов опор `names` сверяются с записанными рядом, иначе ValueError."""
    opora = {f"{o}_h{h}": O.file_sha(o, h) for o in names for h in HORIZONS}
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5), "opora": opora}
