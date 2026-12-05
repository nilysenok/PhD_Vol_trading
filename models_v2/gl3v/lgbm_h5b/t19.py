"""Тест 2019 замороженного протокола (`docs/plany/lgbm/t19/RAZVEDKA.md`) над СВОИМ сырым рядом: пул 2017–2018 (КЛ1 PIT по датам ≤ 2018-12-31) + строки 2019 года (КЛ1 и вес среза заморожены на 2018-12-31).

Модели якорей 2017 и 2019 те же, что на dev (якорь 2019 учится на t⁺ ≤ 2016-12-31), поэтому ряд протокола — строки года ≤ 2019 сырого ряда конфигурации; обучений нет.
Код протокола — как `lgbm_h5a.frames.t19_frames` (копия тела; пакет h5a не правится). Известный ответ — GF175: 0,404545 и `H5-7.SREZ` 0,386889. У непринятой ступени тест не считается (`run_stage`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import pit
from models_v2.gl3v.lgbm_h5a import dev as HD, frames as HF, layer as HL, read as HR, score as HSC, spec as HS
from models_v2.gl3v.lgbm_h5b import judge, spec
from models_v2.gl3v.lgbm_t19 import calib


def protocol_frames(raw: list, P: pd.DataFrame, A: pd.DataFrame) -> list:
    """Кадры замороженного протокола по зёрнам (пул + test), по (date, ticker), с якорем m252."""
    out = []
    for d0 in raw:
        d = d0[d0["date"].dt.year <= 2019][["date", "ticker", "rv", "f", "tp"]].copy()
        d["year"] = d["date"].dt.year
        if d["tp"].max() > HF.T19_TP_LAST:
            raise HR.Refusal(f"ряд теста 2019: t⁺ {d['tp'].max().date()} позже {HF.T19_TP_LAST.date()}")
        hist = d[d["year"] < 2019].sort_values(["date", "ticker"]).reset_index(drop=True)
        c = calib.frozen_factor(hist)
        t = d[d["year"] == 2019].reset_index(drop=True)
        y = t.merge(P[["date", "ticker", "y"]], on=["date", "ticker"], how="left", validate="one_to_one")["y"]
        if not np.allclose(t["rv"], y, rtol=HS.FACT_RTOL):
            raise HR.Refusal("факт теста 2019 ≠ RV панели в t⁺")
        cols = ["date", "ticker", "rv", "f", "tp"]
        h = hist[hist["date"] <= HS.D_STAR].reset_index(drop=True)
        past = h.assign(F=h["f"].to_numpy(float) * pit.factor(h[cols], "KL1"))[cols + ["F"]]
        test = t.assign(F=t["f"].to_numpy(float) * c)[cols + ["F"]]
        z = pd.concat([past.assign(part="pul"), test.assign(part="test")], ignore_index=True)
        out.append(HL.attach(z.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True), A))
    return out


def score_t19(raw: list, P: pd.DataFrame, A: pd.DataFrame) -> dict:
    """М17 теста 2019 версии (`H5-7.SREZ`-слой) и базы (КЛ1) по зёрнам: {'t19': G, 't19_base': F}."""
    fz = HD.staged(protocol_frames(raw, P, A), frozen=True)
    T = [f[f["part"] == "test"].reset_index(drop=True) for f in fz]
    return {"t19": HSC.m17_frames(T, "G"), "t19_base": HSC.m17_frames(T, "F")}


def run_stage(stage: str, accepted: bool, raw: list, P: pd.DataFrame, A: pd.DataFrame) -> dict:
    """Тест 2019 принятой ступени; непринятой — отказ без счёта."""
    if not accepted:
        raise SystemExit(f"отказ: {stage} не принята по (i)–(vii) — тест 2019 у непринятых ступеней не считается")
    r = score_t19(raw, P, A)
    return r | {"планка": spec.PLANKA, "цель": 0.372, "планка достигнута": bool(r["t19"] <= spec.PLANKA)}


def t19_raw_diff(raw: list, paths: spec.Paths, log: list) -> float:
    """max |Δ ln f| сырого ряда конфигурации и ряда теста 2019 GF175 (`t19/…t19.s*`) на строках 2017–2019 (известный ответ: равенство моделей якорей)."""
    worst = 0.0
    for s, d0 in zip(spec.SEEDS, raw):
        p = paths.t19(s)
        t = pd.read_parquet(p, columns=["date", "ticker", "f"])
        log.append({"file": str(p), "bound": "t⁺ ≤ 2020-02-10", "rows": int(len(t))})
        t["date"] = pd.to_datetime(t["date"])
        m = t.merge(d0[["date", "ticker", "f"]], on=["date", "ticker"], how="left", suffixes=("_t", ""))
        if m["f"].isna().any():
            return float("inf")
        worst = max(worst, float(np.abs(np.log(m["f_t"].to_numpy(float)) - np.log(m["f"].to_numpy(float))).max()))
    return worst


def check_known(raw: list, P: pd.DataFrame, A: pd.DataFrame, paths: spec.Paths, log: list) -> tuple:
    """(ok, строка отчёта): код протокола на своём GF175 даёт 0,404545 / 0,386889, сырой f равен ряду t19."""
    r, d = score_t19(raw, P, A), t19_raw_diff(raw, paths, log)
    ok = abs(r["t19_base"] - spec.REF_T19_BASE) <= spec.M17_TOL and abs(r["t19"] - spec.REF_T19) <= spec.M17_TOL and d <= spec.LNF_TOL
    return ok, f"GF175 {r['t19_base']:.6f} (ref {spec.REF_T19_BASE}), H5-7 {r['t19']:.6f} (ref {spec.REF_T19}), max |Δ ln f| к t19 {d:.3g}"
