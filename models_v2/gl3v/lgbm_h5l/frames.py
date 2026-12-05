"""Кадры строк приёма: «сама» / «½ с GF175», с КЛ1 (КЛ1 PIT → срез, `lgbm_h5b.judge.staged_frames`) и без КЛ1 (F = f → срез; только H5-63), и их тест 2019 замороженного протокола.

«Без КЛ1»: gamma уже даёт ожидание RV. Ансамбль без КЛ1: F = √(F_GF175 · f_ступени), где F_GF175 — GF175 под своим КЛ1 (геометрическая модель без КЛ1 несёт Йенсен), затем срез.
Всё — над рядами (date, ticker, rv, tp, f) зёрен; ключи рядов обязаны совпасть; файлов не читают и не пишут.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5a import dev as HD, frames as HF, layer as HL, read as HR, score as HSC
from models_v2.gl3v.lgbm_h5b import judge, spec as S5, t19 as T19
from models_v2.gl3v.lgbm_h5c import rows as R5


def check_keys(a: pd.DataFrame, b: pd.DataFrame) -> None:
    if not (len(a) == len(b) and (a["date"].to_numpy() == b["date"].to_numpy()).all() and (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all()):
        raise ValueError("ключи рядов различаются")


def staged_nokl1(raw: list, P: pd.DataFrame, A: pd.DataFrame) -> list:
    """Сырые ряды зёрен → кадры с F = f (без КЛ1), m252, G (срез), w, npairs."""
    fr = []
    for i, d in enumerate(raw):
        m = HF.seed_frame(d[["date", "ticker", "rv", "f"]], P)
        fr.append(HL.attach(HR.guard_frame(m.assign(F=m["f"].to_numpy(float)), S5.CUT, False, f"зерно {i}"), A))
    return HD.staged(fr)


def ens_nokl1_raw(base_staged: list, cand: list) -> list:
    """Сырые ряды ансамбля без КЛ1: f = √(F_GF175 · f_ступени) по зёрнам (F — столбец кадров GF175 после `judge.staged_frames`); равные веса, не подбираются."""
    out = []
    for b, c in zip(base_staged, cand):
        check_keys(b, c)
        out.append(c.assign(f=np.sqrt(b["F"].to_numpy(float) * c["f"].to_numpy(float))))
    return out


def row_frames(cand: list, base_raw: list, P: pd.DataFrame, A: pd.DataFrame, ens: bool, kl1: bool, base_staged: list | None = None) -> list:
    """Кадры строки приёма по зёрнам: cand — сырой ряд ступени (или контроля), base_raw — сырой GF175 (B0), ens — «½ с GF175», kl1 — применять ли КЛ1."""
    if kl1:
        return judge.staged_frames(R5.ens_raw(base_raw, cand) if ens else cand, P, A)
    if not ens:
        return staged_nokl1(cand, P, A)
    return staged_nokl1(ens_nokl1_raw(base_staged or judge.staged_frames(base_raw, P, A), cand), P, A)


def protocol_nokl1(cand: list, base_raw: list, P: pd.DataFrame, A: pd.DataFrame, ens: bool) -> list:
    """Кадры замороженного протокола теста 2019 без КЛ1: F = f (пул и тест); в ансамбле F = √(F_GF175 · f), F_GF175 — замороженный КЛ1 протокола GF175 (`lgbm_h5b.t19.protocol_frames`)."""
    fr = T19.protocol_frames(cand, P, A)
    if ens:
        bf = T19.protocol_frames(base_raw, P, A)
        for b, c in zip(bf, fr):
            check_keys(b, c)
        return [c.assign(F=np.sqrt(b["F"].to_numpy(float) * c["f"].to_numpy(float))) for b, c in zip(bf, fr)]
    return [c.assign(F=c["f"].to_numpy(float)) for c in fr]


def t19_row(cand: list, base_raw: list, P: pd.DataFrame, A: pd.DataFrame, ens: bool, kl1: bool) -> dict:
    """Тест 2019 строки в замороженном протоколе: {'t19': М17 строки (срез), 't19_base': М17 под её F, планка, цель, достигнута}."""
    if kl1:
        r = T19.score_t19(R5.ens_raw(base_raw, cand) if ens else cand, P, A)
    else:
        fz = HD.staged(protocol_nokl1(cand, base_raw, P, A, ens), frozen=True)
        T = [f[f["part"] == "test"].reset_index(drop=True) for f in fz]
        r = {"t19": HSC.m17_frames(T, "G"), "t19_base": HSC.m17_frames(T, "F")}
    return r | {"планка": S5.PLANKA, "цель": 0.372, "планка достигнута": bool(r["t19"] <= S5.PLANKA)}
