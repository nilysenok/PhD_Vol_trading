"""Р8-ABL, лист ABL-4: счёт dev одного h (карточка `ABL_CARD.md`, разд. 3–5): ряды вариантов, вложения, (42), устойчивость, дубли, решения по dev. Реестра и диска здесь нет; вызывается из `run` после сторожа регистрации.

Вложения (известный ответ, отказ `SpecMismatch` при нарушении): BASE ≡ ряд релиза R11 из единицы цикла 12 (h1 HGT, h5 F5s, h22 HS22ss) побитно; h1: T0 ≡ HH½, L0 ≡ HG (ряд HGr) побитно.
Опора сравнения — BASE (релиз R11: точная версия h1, простые версии h5, h22; различие с точными F5c, HS22s на dev ≤ 0,07 %, C12_DEV). JOINT (h1) — по правилу карточки: признаки, чьё выключение по отдельности дало класс «кандидат»."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from models_v2.gl3v.t4abl import judge as J, ladder as LD, vars as V
from models_v2.gl3v.t4c12 import calc12 as CA, io12 as IO12
from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c9 import stupeni as ST

STORED = {1: {"BASE": "HGT", "T0": "HH½", "L0": "HGr"}, 5: {"BASE": "F5s"}, 22: {"BASE": "HS22ss"}}   # вариант -> имя ряда единицы цикла 12


class SpecMismatch(Exception):
    """Вложение или тождество не выполнены: счёт отказан."""


def _bits(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, float)).view(np.int64)


def check_embedding(h: int, ser: dict, out=IO12.OUT) -> dict:
    """Ряды BASE (и T0, L0 у h1) побитно равны рядам единицы цикла 12; -> {вариант: max |Δ| (0.0)}."""
    u = IO12.load(h, out)["series"]
    res = {}
    for vid, nm in STORED[h].items():
        if vid not in ser:
            continue
        d = float(np.abs(np.asarray(ser[vid]) - np.asarray(u[nm])).max())
        if not np.array_equal(_bits(ser[vid]), _bits(u[nm])):
            raise SpecMismatch(f"вложение: h{h} {vid} ≠ ряд {nm} единицы цикла 12 (не побитно), max |Δ| {d:.3e}")
        res[vid] = d
    return res


def _run(fr: dict, h: int, vid: str, joint=()) -> tuple:
    t0 = time.perf_counter()
    ln, sn = V.variant(fr, h, vid, joint)
    return np.asarray(ln, float), sn, time.perf_counter() - t0


def compute(h: int, fr: dict | None = None, log=print, out=IO12.OUT) -> dict:
    from models_v2.gl3v.t4abl import frames as FR  # noqa: PLC0415

    fr = FR.frame(h, "dev") if fr is None else fr
    key = fr["key"][["date", "ticker", "y", "tp"]].copy()
    order = [i for i in LD.ids(h) if i != "JOINT"]
    ser, snaps, times, rows = {}, {}, {}, {}
    for vid in order:
        ser[vid], sn, times[vid] = _run(fr, h, vid)
        if sn:
            snaps[vid] = CA.snaps_table(sn)
    emb = check_embedding(h, ser, out)
    for vid in order[1:]:
        rows[vid] = J.judge_variant(h, vid, fr, ser["BASE"], ser[vid], key)
    joint = ()
    if h == 1:
        joint = tuple(c for c in LD.HG_COLS if rows["F_" + c]["dev_class"] == J.CAND)
        ser["JOINT"], sn, times["JOINT"] = _run(fr, h, "JOINT", joint)
        if sn:
            snaps["JOINT"] = CA.snaps_table(sn)
        rows["JOINT"] = J.judge_variant(h, "JOINT", fr, ser["BASE"], ser["JOINT"], key, len(joint))
    scores = {k: {"m17": float(ST.m17_of(fr["tk"], fr["y"], v)), "d1": float(FN.scores(key, v, True)["d1"])} for k, v in ser.items()}
    for vid, r in rows.items():
        r["m17"], r["d1"] = scores[vid]["m17"], scores[vid]["d1"]
        r["m17_base"] = scores["BASE"]["m17"]
        r["delta_pct"] = 100.0 * (scores[vid]["m17"] / scores["BASE"]["m17"] - 1.0)
    contr = J.contributions(fr, ser["BASE"], {k: v for k, v in ser.items() if k not in ("BASE", "JOINT")})
    dups = J.dup_pairs(contr)
    log(f"h{h}: вариантов {len(ser) - 1}; BASE М17 dev {scores['BASE']['m17']:.5f}; " + "; ".join(f"{k} {r['dev_class']}" for k, r in rows.items() if r["dev_class"] == J.CAND) + (f"; дублей пар {len(dups)}"))
    xcorr = J.input_corr(np.column_stack([fr["x13"], fr["l5"]]), LD.HG_COLS + ["l5"], fr["tk"]) if h == 1 else []
    return dict(h=h, base="BASE", key=key, series=ser, scores=scores, rows=rows, snaps=snaps, dups=dups, xcorr=xcorr, joint=list(joint), emb=emb, n_rows=len(key),
                times={k: round(v, 3) for k, v in times.items()}, flags={})


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 dev посчитанных пар (BASE — опора, регистрируется как B0 цикла 12, в N не входит)."""
    return {k: v["d1"] for k, v in u["scores"].items()}


def table(u: dict) -> pd.DataFrame:
    rows = []
    for vid, r in u["rows"].items():
        rows.append(dict(h=u["h"], id=vid, role=LD.role_of(u["h"], vid), m17=r["m17"], delta_pct=r["delta_pct"], loss_pct=r["simp"]["loss_pct"], upper90_pct=r["simp"]["upper90_pct"], pass42=r["simp"]["pass"],
                         worst_year=r["rob"]["worst_year"], n_tick_ok=r["rob"]["n_tick_ok"], crisis2020=r["rob"]["crisis"]["2020-02…04"], rob_ok=r["rob"]["ok"], dev_class=r["dev_class"], **r["cx"]))
    return pd.DataFrame(rows)
