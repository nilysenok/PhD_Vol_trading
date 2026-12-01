"""UPR10: ссылки клетки (база решений = точная = рекомендованная), (42), устойчивость по бумагам / годам / кризисным окнам, сложность (43), правило принятия — как `upr8.evalr` (те же пороги).

Принята ступень, если на dev: (1) (42) против базы (точная = база); (2) не меньше MIN_TICKERS бумаг из 17 и MIN_YEARS лет из 5 с потерей ≤ LIM_PCT против базы; (3) потеря в окне 2020-02…04 ≤ LIM_PCT;
(4) реальное сокращение сложности: хотя бы одна мера меньше не менее чем на MIN_CUT_PCT, ни одна не растёт больше чем на GROW_TOL_PCT. Окно 2022-02…03 и full — просмотр, в решении не участвуют.
Числа читаются из рядов; чистые функции от кадров (тесты на синтетике).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import boot, core
from models_v2.gl3v.t2s4 import sel

from . import spec as S

R = S.ROOT / "data/regen/gl3v"
GRP3 = (42, 43, 44)

# клетка -> имя -> (файлы dev по зёрнам, файлы full по зёрнам, КЛ, метка). Ряды h1 хранятся одним файлом full (2017–2025, окно dev читается из него); K1p уже внутри рядов.
REFS = {
    "LG1": {"base": ([[R / f"T3/T3c5.RG4f.full.h1.s{s}.parquet"] for s in GRP3], [[R / f"T3/T3c5.RG4f.full.h1.s{s}.parquet"] for s in GRP3], "KL0", "T3c5.RG4f"),
            "rec": ([[R / "T3/T3c5.F2f.full.h1.s0.parquet"]], [[R / "T3/T3c5.F2f.full.h1.s0.parquet"]], "KL0", "T3c5.F2f")},
    "LG22": {"base": ([[R / f"T3/T3c3.NOES.h22.s{s}.parquet"] for s in GRP3], [[R / f"T3/T3c3.NOES.full.h22.s{s}.parquet"] for s in GRP3], "KL0", "T3c3.NOES"),
             "rec": ([[R / "T3/T3c3.F3.h22.s0.parquet"]], [[R / "T3/T3c3.F3.full.h22.s0.parquet"]], "KL0", "T3c3.F3")},
}


def ref_files(cell: str) -> list:
    return sorted({str(p) for v in REFS[cell].values() for part in (v[0], v[1]) for fs in part for p in fs})


def ref_frames(cell: str, name: str, window: str = "dev") -> list:
    """Кадры ссылки: dev | full. Ряды читаются, обучения нет."""
    dev, full, kl, label = REFS[cell][name]
    return sel.final_frames(sel.raw_frames(dev if window == "dev" else full, S.cell_h(cell)), kl, label, S.cell_h(cell))


def cand_frames(files: list, cell: str) -> list:
    """Кадры кандидата по зёрнам; КЛ базы (KL0 снаружи): новых калибровок не выбирается (Ж-323)."""
    return sel.final_frames(sel.raw_frames([[p] for p in files], S.cell_h(cell)), S.KL[cell], "cand", S.cell_h(cell))


def _pct(a: float, b: float) -> float:
    return 100.0 * (a / b - 1.0)


def compare_add(L: pd.DataFrame, h: int) -> dict:
    """2022–2025 отдельной строкой (просмотр): М17 кандидата и базы, потеря %, односторонний DM p (кандидат лучше)."""
    A = L[L["year"].isin(S.ADD_YEARS)].reset_index(drop=True)
    d = core.dm_m17([], [], h, "full", L=A)
    return {"m17_cand": d["m17_a"], "m17_ref": d["m17_b"], "loss_pct": -d["rel_pct"], "dm_p1": d["p1"], "n_rows": len(A)}


def stability(L: pd.DataFrame) -> dict:
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS["dev"])
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS["dev"])
    t_pct, y_pct = {t: _pct(tk.loc[t, "a"], tk.loc[t, "b"]) for t in tk.index}, {int(y): _pct(yr.loc[y, "a"], yr.loc[y, "b"]) for y in yr.index}
    return {"tickers": t_pct, "years": y_pct, "tickers_ok": int(sum(v <= S.LIM_PCT for v in t_pct.values())), "years_ok": int(sum(v <= S.LIM_PCT for v in y_pct.values())),
            "n_tickers": len(t_pct), "n_years": len(y_pct)}


def window_loss(L: pd.DataFrame, lo: str, hi: str) -> float | None:
    d = pd.to_datetime(L["date"])
    w = L[(d >= pd.Timestamp(lo)) & (d <= pd.Timestamp(hi))]
    if not len(w):
        return None
    g = w.groupby("ticker")[["a", "b"]].mean()
    return _pct(float(g["a"].mean()), float(g["b"].mean()))


def crisis(L: pd.DataFrame) -> dict:
    return {k: window_loss(L, *v) for k, v in S.CRISIS.items()}


def ni(L: pd.DataFrame, h: int) -> dict:
    """(42): `stat.boot.ni_upper`, B = 2000, seed 2811, по готовой таблице потерь."""
    return boot.ni_upper([], [], h, "dev", boot.B_NI, L=L)


def compare(fin: list, ref: list, h: int) -> dict:
    """Кандидат (кадры по зёрнам) против ссылки на dev: (42), устойчивость, кризисные окна. Потери зёрен усредняются (№ 221 а): одно зерно — отказ."""
    assert len(fin) == len(S.SEEDS), "UPR10: кандидат — три зерна, потери усредняются (№ 221 а)"
    L = core.pair_losses(fin, ref, h, "dev")
    core.require_years(L, "dev")
    r = ni(L, h)
    return {"loss_pct": r["loss_pct"], "upper90_pct": r["upper90_pct"], "m17_cand": r["m17_simple"], "m17_ref": r["m17_exact"], "cond_a": r["cond_a"], "cond_b": r["cond_b"],
            "passed": bool(r["accepted"]), "stab": stability(L), "crisis": crisis(L), "n_rows": len(L), "dm_p1": float(core.dm_m17([], [], h, "dev", L=L)["p1"])}


def compare_full(fin: list, ref: list, h: int) -> dict:
    """full (просмотр): М17, потеря, кризисные окна (в т. ч. 2022-02…03), DM p; только для принятых."""
    L = core.pair_losses(fin, ref, h, "full")
    core.require_years(L, "full")
    d = core.dm_m17([], [], h, "full", L=L)
    return {"m17_cand": d["m17_a"], "m17_ref": d["m17_b"], "loss_pct": -d["rel_pct"], "dm_p1": d["p1"], "crisis": crisis(L), "n_rows": len(L)}


def cut_pct(new: dict, old: dict) -> dict:
    return {k: 100.0 * (1.0 - new[k] / old[k]) for k in new if k in old and old[k] and new[k] is not None}


def real_cut(cuts: dict) -> bool:
    return bool(cuts) and max(cuts.values()) >= S.MIN_CUT_PCT and min(cuts.values()) >= -S.GROW_TOL_PCT


def verdict(cmp_base: dict, cmp_exact: dict | None, cuts: dict) -> dict:
    """Принятие ступени: список причин отказа пуст — принята."""
    why = []
    for nm, c in (("база", cmp_base), ("точная", cmp_exact)):
        if c is not None and not c["passed"]:
            why.append(f"(42) против {nm}: потеря {c['loss_pct']:+.2f} %, граница {c['upper90_pct']:+.2f} %")
    st = cmp_base["stab"]
    if st["tickers_ok"] < S.MIN_TICKERS:
        why.append(f"бумаг {st['tickers_ok']} из {st['n_tickers']} < {S.MIN_TICKERS}")
    if st["years_ok"] < S.MIN_YEARS:
        why.append(f"лет {st['years_ok']} из {st['n_years']} < {S.MIN_YEARS}")
    cr = cmp_base["crisis"].get(S.GATE_WINDOW)
    if cr is None or cr > S.LIM_PCT:
        why.append(f"кризис {S.GATE_WINDOW}: {cr if cr is None else format(cr, '+.2f')} % > {S.LIM_PCT}")
    if not real_cut(cuts):
        why.append("нет реального сокращения сложности (≥ 10 % по одной мере, рост других ≤ 2 %)")
    return {"accepted": not why, "why": why}


def meta_complexity(meta_path: Path) -> dict:
    """Меры (43) по мета ряда зерна 42: листья и деревья на модель, входы, время обучения и прогноза (медианы по моделям)."""
    ms = json.loads(Path(meta_path).read_text())["models"]
    return {"leaves": float(np.mean([m["leaves"] for m in ms])), "trees": float(np.mean([m["trees"] for m in ms])), "features": float(np.mean([m["n_inputs"] for m in ms])),
            "n_models": len(ms), "fit_sec": float(np.median([m["fit_sec"] for m in ms])), "pred_sec": float(np.median([m["pred_sec_sber"] for m in ms]))}
