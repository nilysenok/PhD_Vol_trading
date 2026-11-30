"""T3, цикл C10: калибровка на собственном ряде (24), (37) — K1p (в модели) и КЛ1…КЛ6b (по закрытым парам) — и решение (42).

Только сохранённые ряды (прогноз теста + прогноз ES-блока первой модели). Выбор — на строгом dev (t⁺ ≤ 31.12.2021): кадры с t⁺ позже — отказ до счёта.
Выбор не читает full; применение выбранной КЛ к full — по записи решения (`chain.pick_of`). K1p — `post.apply_k`: множитель шага Y из ES-остатков шага Y−1.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import sel
from models_v2.gl3v.t3 import post
from models_v2.gl3v.t3c10 import spec as S

CUT_DEV = pd.Timestamp("2021-12-31")
KEYS = sel.KEYS


def read(files: list, es_files: list) -> tuple:
    """(кадры теста по зёрнам со столбцом tp, ES-прогнозы по зёрнам)."""
    return sel.raw_frames([[f] for f in files], S.H), [pd.read_parquet(f) for f in es_files]


def assert_dev(raw: list) -> None:
    """Выбор калибровки и решения — только на dev: строки с t⁺ > 31.12.2021 в кадрах — отказ (КЛ по full запрещена)."""
    late = [int((r["tp"] > CUT_DEV).sum()) for r in raw]
    assert not any(late), f"в кадрах выбора есть пары с t⁺ > 31.12.2021: {late}"


def apply(variant: str, raw: list, es: list, label: str) -> list:
    """Кадры ряда с калибровкой: KL0 — исходные; K1p — множитель из ES-остатков шага Y−1 (`post.apply_k`); КЛ1…КЛ6b — по закрытым парам (`kal.pit`)."""
    if variant == "KL0":
        return raw
    if variant == "K1p":
        return [post.apply_k("K1p", r, e) for r, e in zip(raw, es)]
    return sel.calibrated(raw, variant, label, S.H)


def final_frames(raw: list, es: list, kl: str, label: str) -> list:
    return [d[KEYS] for d in apply(kl, raw, es, label)]


def choose(dev: dict) -> str:
    """(24): из принятых — самая простая в порядке `S.CALS`, если её М17 не хуже лучшей принятой более чем на 0,5 %; иначе KL0. `dev[variant]` — результат `evalu.check(…, "dev")`."""
    ok = {v: d for v, d in dev.items() if evalu.accepted(d)}
    if not ok:
        return "KL0"
    best = min(d["M17"] for d in ok.values())
    for v in S.CALS:
        if v in ok and ok[v]["M17"] <= best * (1.0 + evalu.TIE / 100.0):
            return v
    return "KL0"


def rows_dev(raw: list, es: list, label: str, check=evalu.check) -> tuple:
    """(строки по вариантам на dev, выбранный вариант) — правило (24) на самом ряде."""
    assert_dev(raw)
    rows = [{"variant": v} | check(evalu.pair_L(raw, apply(v, raw, es, label)), S.H, "dev") for v in S.CALS]
    for r in rows:
        r["accepted"] = evalu.accepted(r)
    pick = choose({r["variant"]: r for r in rows})
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows, pick


def evaluate(raw: list, es: list, label: str, base_fin: list, prev_fin: list | None = None) -> dict:
    """Решение (42) для ряда: КЛ на собственном ряде, потеря и верхняя граница против точной базы, устойчивость, справочно против последней принятой."""
    rows, pick = rows_dev(raw, es, label)
    cand = final_frames(raw, es, pick, label)
    r = sel.ni(cand, base_fin, S.H)
    out = {"pick": pick, "cal_rows": rows, "ni": r, "steady": sel.steadiness(cand, base_fin, S.H), "dev": sel.m17_pair(raw, cand, S.H, "dev"), "accepted": bool(r["accepted"])}
    if prev_fin is not None:
        out["ni_prev"] = sel.ni(cand, prev_fin, S.H)
    return out


def r2(base: list, cand: list) -> tuple:
    """R2 карточки цикла 1 против базы: base, cand — кадры по зёрнам одного порядка (seed 42, 43, 44). (метрики `post.compare`, пройдена ли `post.r2_pass`)."""
    m = post.compare({s: b[KEYS] for s, b in zip(S.SEEDS, base)}, {s: c[KEYS] for s, c in zip(S.SEEDS, cand)}, S.H)
    return m, bool(post.r2_pass(m))
