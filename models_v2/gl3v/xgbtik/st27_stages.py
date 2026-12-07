"""Ступени круга 8, лист К8-Л3 (карточка К8 п. 3, запись «до счёта» 07.12.2026): двойники ступеней с деревьями на НОВОЙ опоре — ряде `st25_ryad.load_opora`.

x ∈ {k — опора П1 (ряд p1), kp — опора П2 (ряд p2)}; имена латиницей:
  T25x_0          опора без деревьев (h 1, 5, 22; справка);
  T25x12_5 → T12_25x12     деревья своей бумаги, как T18gp12_5 → T12_18gp12 (`st14_*`): сетка Т5, кривые по n ∈ NS, 12 собственных признаков по правилу Т11, общий выбор `pick_multi` по якорям 2017…Y (h 1, 5, 22);
  T25xv100_5 → T12_25xv100 общие деревья 17 бумаг, как T20v100_5 → T12_20v100 (`st20_*`): ω = 1, точка 32 (h 5, 22);
  T25xu25         опора + 0,25 поправки деревьев своей бумаги, как T19u25 (`st15_*`) на основе T12_25x12 (h 5, 22).
Три отличия от прообразов: (1) base_margin строки = `opora` её (бумага, дата) из ряда — один и тот же на обучении, валидации и прогнозе, регрессии внутри ячейки нет; (2) входы деревьев = 12 отобранных
собственных + w0, m0, j0, j5, j6, j8, j10, j12 (вместо w0, m0); (3) строки без опоры (`pravilo == "net"`) в обучение и валидацию не входят. Прочее (окна, цель, s², остатки, формы) — как у прообразов.
Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода (st27_* и вызываемые прежние файлы), параметры ступени, В ТОМ ЧИСЛЕ sha файла ряда опоры (подмена ряда — промах кэша), сводка ключей источника.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, st14_stages, st20_stages, store
from .consts import CELLS, HORIZONS, NS
from .st2_stages import SETKA_T5
from .st6_stages import gains_digest
from .st25_k14 import JCOLS

FIRST = 2017
POINT = st20_stages.POINT  # точка сетки Т5 у общих деревьев
W_U = 0.25
VARIANT = {"k": "p1", "kp": "p2"}
N_TREE_COLS = st14_stages.K_SEL + len(st14_stages.TREE_EXTRA) + len(JCOLS)  # 20
ST27: dict = {}
CHAINS: dict = {}
for _x, _v in VARIANT.items():
    ST27[f"T25{_x}_0"] = {"kind": "zero", "x": _x, "source": None, "hs": HORIZONS}
    ST27[f"T25{_x}12_5"] = {"kind": "tune", "x": _x, "source": None, "hs": HORIZONS}
    ST27[f"T12_25{_x}12"] = {"kind": "multi", "x": _x, "source": f"T25{_x}12_5", "hs": HORIZONS}
    ST27[f"T25{_x}v100_5"] = {"kind": "gtune", "x": _x, "source": None, "hs": (5, 22)}
    ST27[f"T12_25{_x}v100"] = {"kind": "gmulti", "x": _x, "source": f"T25{_x}v100_5", "hs": (5, 22)}
    ST27[f"T25{_x}u25"] = {"kind": "u", "x": _x, "source": f"T12_25{_x}12", "hs": (5, 22)}
    CHAINS[f"{_x}12"] = (f"T25{_x}_0", f"T25{_x}12_5", f"T12_25{_x}12")
    CHAINS[f"{_x}v"] = (f"T25{_x}v100_5", f"T12_25{_x}v100")
    CHAINS[f"{_x}u"] = (f"T25{_x}u25",)
ORDER = tuple(s for c in CHAINS.values() for s in c)
CODE_FILES = ("st27_stages.py", "st27_cell.py", "st14_stages.py", "st20_stages.py", "st20_cell.py", "st15_cell.py", "st7_cell.py", "st2_cell.py", "st6_pick.py", "st6_ostatki.py",
              "st6_stages.py", "st12_har.py", "st10_har.py", "st25_k14.py", "st25_p2.py", "st25_ryad.py")


def register() -> None:
    """Имена ступеней К8-Л3 (и прежних) — в словари ТЕКУЩЕГО процесса; формы включает st14_forms ПОСЛЕ этого вызова."""
    from . import otchet_vybor
    st14_stages.register()
    otchet_vybor.N_BY_KIND.setdefault("P20", N_TREE_COLS)
    for s in ST27:
        consts.STAGES[s] = ("P20", False, None)


def variant_of(stage: str) -> str:
    return VARIANT[ST27[stage]["x"]]


def cols_for(stage: str, h: int, year: int, all_cols: list, root: Path = CELLS) -> list:
    """Входы деревьев якоря year: 12 собственных (якорь 2017 — все 23) + w0, m0 (правило T18gp12) + j0, j5, j6, j8, j10, j12; у `T25x_0` — пусто."""
    if ST27[stage]["kind"] == "zero":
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
    sp = ST27[stage]
    out = {"stage": stage, "kind": sp["kind"], "variant": variant_of(stage), "opora_sha": ctx["opora"][f"{variant_of(stage)}_h{h}"], "base_score": 0.0,
           "base_margin": "opora строки из ряда load_opora (ln f); один ряд на обучении, валидации и прогнозе", "no_opora": "строки без опоры не входят в обучение и валидацию",
           "test_rows": "все строки года прогноза с опорой, в том числе без цели (конец декабря 2025)"}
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
    """Ключ ячейки; ctx: matrix, grid, code, cols (234), opora ({«p1_h5»: sha файла ряда}). None — вход не готов."""
    sp = spec(stage, ctx, ticker, h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    """Контекст ключей; sha файлов рядов опоры сверяются с записанными рядом (`.sha256`), иначе ValueError."""
    from . import st25_ryad as R
    opora = {}
    for v in R.VARIANTS:
        for h in HORIZONS:
            have, want = store.sha_file(R.path(v, h)), R.sha_path(v, h).read_text().split()[0]
            if have != want:
                raise ValueError(f"ряд опоры {v} h{h}: sha256 не равен записанному")
            opora[f"{v}_h{h}"] = have
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5), "opora": opora}
