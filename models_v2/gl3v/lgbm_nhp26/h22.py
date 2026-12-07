"""h22 `H22-NHS.DS` (без сигнала) и с сигналом (K1), шаг 2026. Члены F3 и MON шага 2026 (обучение — цель ≤ 31.12.2024) уже лежат в рядах full (5 дат 05–12.01.2026): обучений нет.
Слои версии — `lgbm_h22m.pipeline.build` (календарь PIT, срез, пол, потолок, K1) с окном full до 2026-02-03; затем слой `S` (`lgbm_nhs.forms.slay`) и K1 заново (`forms.with_k1`).
Части 2017–2025 сверяются с рядами ворот (`H22-11.ENS.K`, `H22-18.ENSK1.K` и их g², `H22-NHS.DS` оба столбца) по ln, 1e-12.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nhp26 import guard, spec


def build(root: Path) -> dict:
    """{D (кадр), ens (ряд D), k1 (ряд D с K1), g2, tcal, tp}: пайплайн ворот `.K` на окне до 2026-02-03; предикат даты при чтении во всех входах."""
    from models_v2.gl3v.lgbm_h22f import window as W1
    from models_v2.gl3v.lgbm_h22m import pipeline, window as WM
    win = W1.Window("full", W1.SERIES_FULL, W1.FIRST, spec.LIMIT, None)
    with guard.limits():
        o = pipeline.build(Path(root), win, WM.CANDS["H22-18.ENSK1.K"], "pit", cal_file=WM.CAL_PIT)
    D = o["e"].D
    guard.check_dates(D, "кадр h22")
    return {"D": D, "ens": np.asarray(o["S"]["ENS"], float), "k1": np.asarray(o["f"], float), "g2": np.asarray(o["g2"], float), "tcal": o["tcal"], "tp": o["tp"]}


def _cmp(D: pd.DataFrame, arr: np.ndarray, gate: pd.DataFrame, col: str, what: str) -> float:
    """Часть 2017–2025 столбца `arr` кадра D против столбца `col` ряда ворот."""
    m = (D["date"].dt.year <= 2025).to_numpy()
    return guard.sverka(D.loc[m, ["date", "ticker"]].assign(f=arr[m]), gate[["date", "ticker", col]].rename(columns={col: "f"}), what=what)


def run(root: Path = spec.EXT) -> dict:
    from models_v2.gl3v.lgbm_nhs import forms, source
    t0 = time.time()
    o = build(root)
    D = o["D"]
    ge, gk = (pd.read_parquet(spec.REG / f"h22m/{n}.full.h22.parquet") for n in ("H22-11.ENS.K", "H22-18.ENSK1.K"))
    mx = [_cmp(D, o["ens"], ge, "f", "h22 ряд D (ENS.K)"), _cmp(D, o["k1"], gk, "f", "h22 ряд D+K1 (ENSK1.K)")]
    m = (D["date"].dt.year <= 2025).to_numpy()
    if not np.array_equal(D.loc[m, ["date", "ticker"]].to_numpy(), gk[["date", "ticker"]].to_numpy()) or not np.allclose(o["g2"][m], gk["g2"].to_numpy(float), rtol=0, atol=1e-15):
        raise guard.Refusal("h22: g² части 2017–2025 не равна g² ряда ворот")
    base = source.Base(22, [source.attach(D[["date", "ticker", "rv", "tp"]].assign(F=o["ens"]), source.read_opora(22, spec.LIMIT), True)], g2=o["g2"], label="DS")
    frames, _ = forms.slay(base)
    fk = forms.with_k1(frames, base.g2)
    gs = pd.read_parquet(spec.REG / spec.VERSIONS["h22"][2])
    for fr, flag in ((frames, False), (fk, True)):
        mx.append(guard.sverka(guard.split_year(fr[0])[0], gs[gs["k1"] == flag], "F", "F", f"h22 D+S{' + K1' if flag else ''}"))
    s26 = (D["date"].dt.year == 2026).to_numpy()
    nat = int(np.isnat(o["tcal"][s26]).sum())
    info = {"строк_2026": int(s26.sum()), "дат_2026": int(D.loc[s26, "date"].nunique()), "tcal_NaT_2026": nat, "tcal≠tp_панели_2026": int((~np.isnat(o["tcal"][s26]) & (o["tcal"][s26] != o["tp"][s26])).sum()), "секунд": round(time.time() - t0)}
    return {"h22": {"frames": frames, "col": "F", "mx": max(mx), "info": info}, "h22k": {"frames": fk, "col": "F", "mx": max(mx), "info": info}}
