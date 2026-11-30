"""UPR8: ссылки клетки (база решений, точная, рекомендованная), КЛ на собственном ряде (24), (42), устойчивость по бумагам / годам / кризисным окнам, сложность (43), правило принятия.

Принята ступень, если на dev: (1) (42) против базы решений и против точной (если точная — другая спецификация); (2) не меньше MIN_TICKERS бумаг из 17 и MIN_YEARS лет из 5 с потерей ≤ LIM_PCT против базы;
(3) потеря в окне 2020-02…04 ≤ LIM_PCT; (4) реальное сокращение сложности: хотя бы одна мера меньше не менее чем на MIN_CUT_PCT, ни одна не больше. Окно 2022-02…03 и full — просмотр (71), в решении не участвуют.
Числа читаются из рядов; чистые функции от кадров (тесты на синтетике).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import boot, core, series as sser
from models_v2.gl3v.t1s import s_calc as C1
from models_v2.gl3v.t1s2 import s2_calc as C2
from models_v2.gl3v.t2s4 import sel

from . import spec as S

R = S.ROOT / "data/regen/gl3v"
KLS_HJ = ("KL1", "KL2", "KL3", "KL6", "KL6b")
GRP3 = (42, 43, 44)


def _g(pat: str, seeds=GRP3) -> list:
    return [R / pat.format(s=s) for s in seeds]


# клетка -> имя -> (файлы dev по зёрнам, файлы full по зёрнам, КЛ | None — ряд уже с КЛ, метка КЛ)
REFS = {
    "HJ1": {"base": ([[R / "T1/T1s5.Z.K1E1.KL0.dev.h1.parquet"]], [[R / "T1/T1s5.Z.K1E1.KL0.full.h1.parquet"]], None, "T1S5.h1"),
            "exact": ([[R / "KAL/KAL.HARJ.KL1.dev.h1.parquet"]], [[R / "KAL/KAL.HARJ.KL1.full.h1.parquet"]], None, "FINAL")},
    "HJ5": {"base": ([[R / "T1/T1S7.h5.Z.E2P6.KL1.dev.parquet"]], [[R / "T1/T1S7.h5.Z.E2P6.KL1.full.parquet"]], None, "E2P6"),
            "exact": ([[R / "T1/T1c10.E1.KL1.dev.h5.parquet"]], [[R / "T1/T1c10.E1.KL1.full.h5.parquet"]], None, "E1")},
    "HJ22": {"base": ([[R / "T1/T1c10.J1b.KL0.dev.h22.parquet"]], [[R / "T1/T1c10.J1b.KL0.full.h22.parquet"]], None, "J1b")},
    "XG1": {"base": ([[R / f"T2/T2S5.D4_h1_dev_s{s}.parquet"] for s in GRP3], [[R / f"T2/T2S5.D4_h1_dev_s{s}.parquet", R / f"T2/T2S5.D4_h1_add_s{s}.parquet"] for s in GRP3], "KL1", "T2S5.D4"),
            "rec": ([[R / "T2/T2S5.S1_h1_dev_s42.parquet"]], [[R / "T2/T2S5.S1_h1_dev_s42.parquet", R / "T2/T2S5.S1_h1_add_s42.parquet"]], "KL1", "T2S5.S1")},
    "XG5": {"base": ([[R / f"T2/T2S5.K2_h5_dev_s{s}.parquet"] for s in GRP3], [[R / f"T2/T2S5.K2_h5_dev_s{s}.parquet", R / f"T2/T2S5.K2_h5_add_s{s}.parquet"] for s in GRP3], "KL1", "T2S5.K2"),
            "exact": ([[R / f"U/T2S2/D1_h5_s{s}.parquet"] for s in GRP3], [[R / f"U/T2S2/D1_h5_s{s}.parquet"] for s in GRP3], "KL1", "T2S2.D1")},
    "XG22": {"base": ([[R / f"U/T2S4/D3_h22_s{s}.parquet"] for s in GRP3], [[R / f"U/T2S4/D3_h22_s{s}.parquet"] for s in GRP3], "KL0", "T2S4.D3"),
             "rec": ([[R / "U/T2S4/Kc_h22_s42.parquet"]], [[R / "U/T2S4/Kc_h22_s42.parquet"]], "KL0", "T2S4.Kc")},
    "LG5": {"base": ([[R / f"T3/T3S4.h5.K2.h5.s{s}.parquet"] for s in GRP3], [[R / f"T3/T3S4.h5.K2.h5.s{s}.parquet", R / f"T3/T3S4.h5.K2.full.h5.s{s}.parquet"] for s in GRP3], "KL1", "T3S4.K2"),
            "exact": ([[R / f"T3/T3S2.R2.h5.s{s}.parquet"] for s in GRP3], [[R / f"T3/T3S2.R2.h5.s{s}.parquet", R / f"T3/T3S2.R2.full.h5.s{s}.parquet"] for s in GRP3], "KL1", "T3S2.R2"),
            "rec": ([[R / "T3/T3S4.h5.S1.h5.s42.parquet"]], [[R / "T3/T3S4.h5.S1.h5.s42.parquet", R / "T3/T3S4.h5.S1.full.h5.s42.parquet"]], "KL1", "T3S4.S1")},
}


def ref_files(cell: str) -> list:
    return sorted({str(p) for v in REFS[cell].values() for part in (v[0], v[1]) for fs in part for p in fs})


def ref_frames(cell: str, name: str, window: str = "dev") -> list:
    """Кадры ссылки (с её КЛ): dev | full. Ряды читаются, обучения нет."""
    dev, full, kl, label = REFS[cell][name]
    files, h = (dev if window == "dev" else full), S.cell_h(cell)
    if kl is None:
        return [sser.read_frame(fs[0]) if len(fs) == 1 else pd.concat([sser.read_frame(p) for p in fs], ignore_index=True) for fs in files]
    return sel.final_frames(sel.raw_frames(files, h), kl, label, h)


def kl_of_cand(cell: str, raws: list, label: str) -> tuple:
    """(КЛ, строки правила (24), итоговые кадры) на СОБСТВЕННОМ ряде кандидата (37); у HAR-J с K1 внутри — KL0; бустинги — варианты `t2s4.sel.VARIANTS`."""
    h = S.cell_h(cell)
    if S.CELLS[cell][0] == "harj":
        if any(pd.to_datetime(r["tp"]).max() > pd.Timestamp("2021-12-31") for r in raws):
            raise ValueError("выбор КЛ — только на dev (t⁺ ≤ 31.12.2021)")
        pick, rows, fin = C2.select(raws[0], h, KLS_HJ)
        return pick, rows, [fin]
    rows, pick = sel.rows_dev(raws, label, h)
    return pick, rows, sel.final_frames(raws, pick, label, h)


def kl_of_full(cell: str, raw: pd.DataFrame, kl: str) -> list:
    """Кадр HAR-J на full с КЛ, выбранной на dev (множитель по закрытым парам t⁺ ≤ d, причинен)."""
    return [C1.calibrate(raw, S.cell_h(cell), kl)]


def compare_add(L: pd.DataFrame, h: int) -> dict:
    """2022–2025 отдельной строкой (просмотр, 71): М17 кандидата и базы, потеря %, односторонний DM p (кандидат лучше)."""
    A = L[L["year"].isin(S.ADD_YEARS)].reset_index(drop=True)
    d = core.dm_m17([], [], h, "full", L=A)
    return {"m17_cand": d["m17_a"], "m17_ref": d["m17_b"], "loss_pct": -d["rel_pct"], "dm_p1": d["p1"], "n_rows": len(A)}


def _pct(a: float, b: float) -> float:
    return 100.0 * (a / b - 1.0)


def stability(L: pd.DataFrame) -> dict:
    """Потеря % против базы по бумагам, годам dev и окнам (L — таблица потерь пары: a — кандидат, b — база; окно dev)."""
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS["dev"])
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS["dev"])
    t_pct, y_pct = {t: _pct(tk.loc[t, "a"], tk.loc[t, "b"]) for t in tk.index}, {int(y): _pct(yr.loc[y, "a"], yr.loc[y, "b"]) for y in yr.index}
    return {"tickers": t_pct, "years": y_pct, "tickers_ok": int(sum(v <= S.LIM_PCT for v in t_pct.values())), "years_ok": int(sum(v <= S.LIM_PCT for v in y_pct.values())),
            "n_tickers": len(t_pct), "n_years": len(y_pct)}


def window_loss(L: pd.DataFrame, lo: str, hi: str) -> float | None:
    """Потеря % в окне дат прогноза: средняя по бумагам от средней потери бумаги (как М17); нет строк — None."""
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
    """Кандидат (кадры с КЛ) против ссылки на dev: (42), устойчивость, кризисные окна."""
    L = core.pair_losses(fin, ref, h, "dev")
    core.require_years(L, "dev")
    r = ni(L, h)
    return {"loss_pct": r["loss_pct"], "upper90_pct": r["upper90_pct"], "m17_cand": r["m17_simple"], "m17_ref": r["m17_exact"], "cond_a": r["cond_a"], "cond_b": r["cond_b"],
            "passed": bool(r["accepted"]), "stab": stability(L), "crisis": crisis(L), "n_rows": len(L)}


def compare_full(fin: list, ref: list, h: int) -> dict:
    """full (просмотр, 71): М17, потеря, кризисные окна (в т. ч. 2022-02…03), DM p; только для принятых."""
    L = core.pair_losses(fin, ref, h, "full")
    core.require_years(L, "full")
    d = core.dm_m17([], [], h, "full", L=L)
    return {"m17_cand": d["m17_a"], "m17_ref": d["m17_b"], "loss_pct": -d["rel_pct"], "dm_p1": d["p1"], "crisis": crisis(L), "n_rows": len(L)}


def cut_pct(new: dict, old: dict) -> dict:
    """Сокращение мер сложности, % (положительное — меньше); меры, которых нет в обоих словарях, пропускаются."""
    return {k: 100.0 * (1.0 - new[k] / old[k]) for k in new if k in old and old[k] and new[k] is not None}


def real_cut(cuts: dict) -> bool:
    return bool(cuts) and max(cuts.values()) >= S.MIN_CUT_PCT and min(cuts.values()) >= -S.GROW_TOL_PCT


def verdict(cmp_base: dict, cmp_exact: dict | None, cuts: dict) -> dict:
    """Принятие ступени по критериям п. 11 (карточка): список причин отказа пуст — принята."""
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
    """Меры (43) бустинга по мета ряда зерна 42: листья и деревья на модель, входы, время обучения и прогноза (медианы по моделям)."""
    ms = json.loads(Path(meta_path).read_text())["models"]
    tr = [m.get("trees", m.get("n_trees")) for m in ms]
    return {"leaves": float(np.mean([m["leaves"] for m in ms])), "trees": float(np.mean(tr)), "features": float(np.mean([m["n_inputs"] for m in ms])), "n_models": len(ms),
            "fit_sec": float(np.median([m["fit_sec"] for m in ms])), "pred_sec": float(np.median([m["pred_sec_sber"] for m in ms if "pred_sec_sber" in m]))}


def spec_complexity(sp, kl: str) -> dict:
    return {"params": S.n_params(sp, kl), "features": S.n_features(sp)}
