"""Ступени круга 9, лист К9-Л2 (карточка К9 п. 3–4, запись «до счёта» 07.12.2026 18:25): деревья на опоре s ∈ {k, g, m} со связью z ∈ {q, c}.

  T26s_0              опора без деревьев (h 1, 5, 22; справка; ŷ = опора);
  T26sz12_5 → T12_26sz12      деревья своей бумаги (как T12_18gp12 / T12_25x12): сетка Т5, кривые по n ∈ NS, 12 собственных признаков + w0, m0, j0…j12, общий выбор `pick_multi` (h 1, 5, 22);
  T26szv100_5 → T12_26szv100  общие деревья 17 бумаг (ω = 1, точка 32; h 1, 5, 22);
  T26szu25            опора + 0,25 поправки деревьев своей бумаги на основе T12_26sz12 (h 5, 22).
Связь q: `reg:gamma`, метка — RV цели, base_margin = ln опоры, прогноз = опора · exp(сумма деревьев), форма одна — G0 (exp хранимого ŷ). Связь c: квадрат ошибки ln(RV + EPS), base_margin =
ln опоры + c(бумага, год) (`st29_opora`). Хранимое `yhat` — ln прогноза RV в обоих случаях (читатели пакета работают без изменений).
Ячейка своей бумаги без обучающих строк модели настройки (опоры нет у ранних строк; якорь 2017) даёт опору без деревьев (у c — с сдвигом), в общий выбор точки не входит; число таких ячеек — в журнал.
Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода, параметры ступени, В ТОМ ЧИСЛЕ sha файла ряда опоры, связь и определение сдвига (подмена ряда — промах кэша).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, st14_stages, st20_stages, st29_opora as O, store
from .consts import CELLS, HORIZONS, NS
from .st2_stages import SETKA_T5
from .st6_stages import gains_digest
from .st25_k14 import JCOLS

FIRST = 2017
POINT = st20_stages.POINT
W_U = 0.25
LINKS = ("q", "c")
N_TREE_COLS = st14_stages.K_SEL + len(st14_stages.TREE_EXTRA) + len(JCOLS)
ST29: dict = {}
CHAINS: dict = {}
for _s in O.OPORY:
    ST29[f"T26{_s}_0"] = {"kind": "zero", "s": _s, "z": None, "source": None, "hs": HORIZONS}
    CHAINS[f"{_s}0"] = (f"T26{_s}_0",)
    for _z in LINKS:
        _p = f"{_s}{_z}"
        ST29[f"T26{_p}12_5"] = {"kind": "tune", "s": _s, "z": _z, "source": None, "hs": HORIZONS}
        ST29[f"T12_26{_p}12"] = {"kind": "multi", "s": _s, "z": _z, "source": f"T26{_p}12_5", "hs": HORIZONS}
        ST29[f"T26{_p}v100_5"] = {"kind": "gtune", "s": _s, "z": _z, "source": None, "hs": HORIZONS}
        ST29[f"T12_26{_p}v100"] = {"kind": "gmulti", "s": _s, "z": _z, "source": f"T26{_p}v100_5", "hs": HORIZONS}
        ST29[f"T26{_p}u25"] = {"kind": "u", "s": _s, "z": _z, "source": f"T12_26{_p}12", "hs": (5, 22)}
        CHAINS[f"{_p}12"] = (f"T26{_p}12_5", f"T12_26{_p}12")
        CHAINS[f"{_p}v"] = (f"T26{_p}v100_5", f"T12_26{_p}v100")
        CHAINS[f"{_p}u"] = (f"T26{_p}u25",)
CODE_FILES = ("st29_stages.py", "st29_opora.py", "st29_cell.py", "st29_group.py", "st14_stages.py", "st20_stages.py", "st15_cell.py", "st7_cell.py", "st2_cell.py", "st6_pick.py",
              "st6_ostatki.py", "st6_stages.py", "st12_har.py", "st10_har.py", "st25_k14.py", "st25_ryad.py")


def stages_of_opora(s: str) -> list:
    """Ступени опоры s в порядке счёта: T26s_0, затем цепочки q и c (своя бумага, общие деревья, 0,25 поправки)."""
    return [st for ch in [f"{s}0"] + [f"{s}{z}{k}" for z in LINKS for k in ("12", "v", "u")] for st in CHAINS[ch]]


def register() -> None:
    """Имена ступеней К9-Л2 (и прежних, включая st27) — в словари ТЕКУЩЕГО процесса; формы включает st14_forms ПОСЛЕ этого вызова."""
    from . import otchet_vybor, st27_stages
    st27_stages.register()
    otchet_vybor.N_BY_KIND.setdefault("P20", N_TREE_COLS)
    for st in ST29:
        consts.STAGES[st] = ("P20", False, None)


def opora_of(stage: str) -> str:
    return ST29[stage]["s"]


def link_of(stage: str) -> str:
    """Связь ступени; у `T26s_0` (опора без деревьев) начальное приближение = опора, как у q."""
    return ST29[stage]["z"] or "q"


def cols_for(stage: str, h: int, year: int, all_cols: list, root: Path = CELLS) -> list:
    """Входы деревьев якоря year: 12 собственных (якорь 2017 — все 23) + w0, m0 (правило T18gp12) + j0, j5, j6, j8, j10, j12; у `T26s_0` — пусто."""
    if ST29[stage]["kind"] == "zero":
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
    sp, s, z = ST29[stage], opora_of(stage), link_of(stage)
    out = {"stage": stage, "kind": sp["kind"], "opora": s, "opora_sha": ctx["opora"][f"{s}_h{h}"], "link": z, "base_score": 0.0,
           "objective": "reg:gamma (метка RV цели, строки RV <= 0 не входят)" if z == "q" else "reg:squarederror (метка ln(RV + EPS))",
           "base_margin": "ln опоры" if z == "q" else f"ln опоры + c(бумага, год строки); c — среднее (ln(RV цели + EPS) − ln опоры) по строкам с целью до 01.01.y, порог {O.MIN_PAR}, иначе 0",
           "no_opora": "строки без опоры не входят в обучение и валидацию", "no_train": "бумага без обучающих строк настройки — опора без деревьев, вне общего выбора",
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
    """Ключ ячейки; ctx: matrix, grid, code, cols (234), opora ({«k_h5»: sha файла ряда}). None — вход не готов."""
    sp = spec(stage, ctx, ticker, h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list, names=("k",)) -> dict:
    """Контекст ключей; sha файлов рядов опоры имён `names` сверяются с записанными рядом, иначе ValueError."""
    opora = {f"{s}_h{h}": O.file_sha(s, h) for s in names for h in HORIZONS}
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5), "opora": opora}
