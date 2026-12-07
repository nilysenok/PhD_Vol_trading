"""Ступени круга 11, лист К11-Л2 (карточка К11 п. 3, запись «до счёта» 07.12.2026): деревья на опорах круга 11 и ПРОИЗВОДНЫЕ ступени с долей поправки и запретом поправки на выходных.

  T28o_0                      опора без деревьев (h 1, 5, 22; восемь опор: lpc62k lpc62g lpc62m l0c62g lxc62g lxc62m lpceg st);
  T28obt_5 → T12_28obt        деревья своей бумаги (как T12_27o12: сетка Т5, кривые по n, 12 признаков + w0, m0, j0…j12, общий выбор `pick_multi`; h 1, 5, 22);
  T28ovt_5 → T12_28ovt        общие деревья 17 бумаг (ω = 1, точка 32; h 1, 5, 22);
  T28ob{u}, T28ov{u}          ПРОИЗВОДНЫЕ (без нового выбора): ŷ = опора + (u/100)·(деревья − опора) в ln; на строках с датой прогноза в сб/вс — ровно опора; u ∈ {25, 50, 75, 100}; h 1, 5, 22.
Опоры с деревьями — семь (шесть новых и `st`); у `st` деревья — готовые ячейки круга 10 `T12_27st12`, `T12_27stv100` (пересчёта нет). Деревья новых опор считает код круга 10 (`st32_cell`) через реестры ST32 и ST29:
`register()` добавляет ступени в них и в `consts.STAGES`, `unregister()` снимает. Ключ ячейки = sha матрицы, SETKA_T5, sha кода (st32 + st35), параметры ступени, В ТОМ ЧИСЛЕ sha файла ряда СВОЕЙ опоры;
у производных — ещё доля, правило выходных и ключ(и) ячеек источника (подмена ряда или источника — промах кэша).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, st32_stages as S32, st35_opora as O, store
from .consts import CELLS, HORIZONS
from .st2_stages import SETKA_T5

FIRST = 2017
US = (25, 50, 75, 100)
FAMS = ("v", "b")  # общие деревья / деревья своей бумаги
ST35: dict = {}
CHAINS: dict = {}
_EXTRA: list = []  # опоры-замены, добавленные `register(extra=…)` (тесты)
CODE_FILES = ("st35_stages.py", "st35_opora.py", "st35_derive.py")
WEEKEND = "поправка деревьев на строках с датой прогноза в субботу или воскресенье (weekday ≥ 5) равна нулю: ŷ = опора, и при u = 100"


def family_names(o: str, fam: str) -> list:
    """Четыре доли одной семьи: T28o{v|b}25 … T28o{v|b}100."""
    return [f"T28{o}{fam}{u}" for u in US]


def tree_stage(o: str, fam: str) -> str:
    """Ячейки деревьев, из прогнозов которых строятся доли: у `st` — готовые круга 10, у новых опор — `T12_28obt` / `T12_28ovt`."""
    if o == "st":
        return "T12_27stv100" if fam == "v" else "T12_27st12"
    return f"T12_28{o}vt" if fam == "v" else f"T12_28{o}bt"


def add_opora(o: str, zero: bool = True, trees: bool = True) -> None:
    """Ступени опоры o в реестр модуля (`ST35`, `CHAINS`)."""
    if zero:
        ST35[f"T28{o}_0"] = {"kind": "zero", "o": o, "source": None, "hs": HORIZONS}
        CHAINS[f"{o}0"] = (f"T28{o}_0",)
    if not trees:
        return
    if o != "st":
        ST35[f"T28{o}bt_5"] = {"kind": "tune", "o": o, "source": None, "hs": HORIZONS}
        ST35[f"T12_28{o}bt"] = {"kind": "multi", "o": o, "source": f"T28{o}bt_5", "hs": HORIZONS}
        ST35[f"T28{o}vt_5"] = {"kind": "gtune", "o": o, "source": None, "hs": HORIZONS}
        ST35[f"T12_28{o}vt"] = {"kind": "gmulti", "o": o, "source": f"T28{o}vt_5", "hs": HORIZONS}
        CHAINS[f"{o}bt"] = (f"T28{o}bt_5", f"T12_28{o}bt")
        CHAINS[f"{o}vt"] = (f"T28{o}vt_5", f"T12_28{o}vt")
    for fam in FAMS:
        names = tuple(family_names(o, fam))
        for st, u in zip(names, US):
            ST35[st] = {"kind": "d", "o": o, "fam": fam, "u": u, "source": tree_stage(o, fam), "hs": HORIZONS}
        CHAINS[f"{o}d{fam}"] = names


for _o in O.NAMES:
    add_opora(_o, True, _o in O.TREES)


def stages_of_opora(o: str, trees: bool = True) -> list:
    """Ступени опоры o в порядке счёта: T28o_0; деревья (общие, своей бумаги); производные (общие, своей бумаги)."""
    ch = [f"{o}0"] + ([f"{o}vt", f"{o}bt", f"{o}dv", f"{o}db"] if trees else [])
    return [s for c in ch if c in CHAINS for s in CHAINS[c]]


def is_derived(stage: str) -> bool:
    return ST35[stage]["kind"] == "d"


def family(stage: str) -> list:
    sp = ST35[stage]
    return family_names(sp["o"], sp["fam"])


def family_key(stage: str):
    """Ключ задания: у производной — (опора, семья), у остальных — сама ступень."""
    sp = ST35[stage]
    return (sp["o"], sp["fam"]) if sp["kind"] == "d" else stage


def opora_of(stage: str) -> str:
    return ST35[stage]["o"]


def register(extra: tuple = ()) -> None:
    """Имена ступеней К11-Л2 (и круга 10, 9, 8, прежних) — в словари ТЕКУЩЕГО процесса; extra — опоры-замены для тестов (p1…); формы включает st14_forms ПОСЛЕ этого вызова."""
    from . import st29_stages as S29
    S32.register()
    for o in extra:
        if f"T28{o}_0" not in ST35:
            add_opora(o)
            _EXTRA.append(o)
    for st, sp in ST35.items():
        S29.ST29[st] = {"kind": sp["kind"], "s": sp["o"], "z": "l", "source": sp["source"], "hs": sp["hs"]}
        consts.STAGES[st] = ("P20", False, None)
        if sp["kind"] != "d":
            S32.ST32[st] = {"kind": sp["kind"], "o": sp["o"], "source": sp["source"], "hs": sp["hs"]}


def unregister() -> None:
    """Снимает ступени К11-Л2 из реестров круга 9, круга 10 и пакета; опоры-замены (extra) убирает и из ST35."""
    from . import st29_stages as S29
    for st in ST35:
        S29.ST29.pop(st, None)
        consts.STAGES.pop(st, None)
        S32.ST32.pop(st, None)
    for o in _EXTRA:
        for st in [s for s, sp in ST35.items() if sp["o"] == o]:
            ST35.pop(st)
        for c in [c for c in CHAINS if c.startswith(o) and c[len(o):] in ("0", "vt", "bt", "dv", "db")]:
            CHAINS.pop(c)
    _EXTRA.clear()


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(S32.code_sha().encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def source_keys(stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ(и) ячеек источника производной ступени: своя бумага — ключ её ячейки; общие деревья — сводка ключей 17 бумаг. None, если ячейка источника не готова."""
    sp = ST35[stage]
    ts = [ticker] if sp["fam"] == "b" else list(data.TICKERS)
    keys = []
    for t in ts:
        pq, js = store.paths(sp["source"], t, h, year, root)
        if not (pq.exists() and js.exists()):
            return None
        keys.append(json.loads(js.read_text()).get("key"))
    return keys[0] if sp["fam"] == "b" else hashlib.sha256("|".join(map(str, keys)).encode()).hexdigest()


def spec_d(stage: str, ctx: dict, ticker: str, h: int, year: int, root: Path = CELLS):
    sp = ST35[stage]
    sk = source_keys(stage, ticker, h, year, root)
    if sk is None:
        return None
    return {"stage": stage, "kind": "d", "opora": sp["o"], "opora_sha": ctx["opora"][f"{sp['o']}_h{h}"], "link": "l", "u": sp["u"], "tree": "own" if sp["fam"] == "b" else "common", "source": sp["source"],
            "source_key": sk, "weekend": WEEKEND, "formula": "ŷ = опора + (u/100)(деревья − опора) в ln; s²-обуч. — final_train, s²-вал. и остатки — валидация модели без года Y−1, от ŷ ЭТОЙ доли",
            "retrain": "деревья источника в точке его json переобучены с той же опорой (как T19u25 / T27ou25)"}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx — `make_ctx`. None — вход (total_gain, ячейки источника) не готов."""
    if not is_derived(stage):
        return S32.key(ctx, stage, ticker, h, year, root)
    sp = spec_d(stage, ctx, ticker, h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list, names) -> dict:
    """Контекст ключей; sha файлов рядов опор `names` сверяются с записанными рядом, иначе ValueError."""
    opora = {f"{o}_h{h}": O.file_sha(o, h) for o in names for h in HORIZONS}
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5), "opora": opora}
