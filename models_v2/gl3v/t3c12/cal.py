"""T3, цикл C12: калибровка на собственном ряде (24), (37) — K1p (h1, по ES-остаткам), КЛ1…КЛ6b (по закрытым парам, `kal.pit`) и КЛБ / КЛБ4 (`kalb`) — и R2 против основы.

Только сохранённые ряды. Выбор — на строгом dev (t⁺ ≤ 31.12.2021): кадры с t⁺ позже — отказ до счёта. Выбор не читает full; применение выбранной КЛ к full — по записи решения.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import sel
from models_v2.gl3v.t3 import post
from models_v2.gl3v.t3c12 import kalb, spec as S

CUT_DEV = pd.Timestamp("2021-12-31")
KEYS = sel.KEYS


def read(files: list, es_files: list | None, h: int) -> tuple:
    """(кадры теста по зёрнам со столбцом tp, ES-прогнозы по зёрнам или None)."""
    return sel.raw_frames([[f] for f in files], h), ([pd.read_parquet(f) for f in es_files] if es_files else None)


def assert_dev(raw: list) -> None:
    """Выбор калибровки и решения — только на dev: строки с t⁺ > 31.12.2021 в кадрах — отказ (КЛ по full запрещена)."""
    late = [int((r["tp"] > CUT_DEV).sum()) for r in raw]
    assert not any(late), f"в кадрах выбора есть пары с t⁺ > 31.12.2021: {late}"


def apply(variant: str, raw: list, es: list | None, label: str, h: int) -> list:
    """Кадры ряда с калибровкой: KL0 — исходные; K1p — множитель из ES-остатков шага Y−1 (только h1); КЛБ / КЛБ4 — `kalb`; КЛ1…КЛ6b — по закрытым парам (`kal.pit`)."""
    if variant == "KL0":
        return raw
    if variant == "K1p":
        assert es is not None, "K1p: нужны ES-остатки (h1)"
        return [post.apply_k("K1p", r, e) for r, e in zip(raw, es)]
    if variant in S.NEW_CALS:
        return [kalb.calibrate(r, variant) for r in raw]
    return sel.calibrated(raw, variant, label, h)


def final_frames(raw: list, es: list | None, kl: str, label: str, h: int) -> list:
    return [d[KEYS] for d in apply(kl, raw, es, label, h)]


def choose(dev: dict, order: tuple) -> str:
    """(24): из принятых — самая простая в порядке `order`, если её М17 не хуже лучшей принятой более чем на 0,5 %; иначе KL0. `dev[variant]` — результат `evalu.check(…, "dev")`."""
    ok = {v: d for v, d in dev.items() if evalu.accepted(d)}
    if not ok:
        return "KL0"
    best = min(d["M17"] for d in ok.values())
    for v in order:
        if v in ok and ok[v]["M17"] <= best * (1.0 + evalu.TIE / 100.0):
            return v
    return "KL0"


def rows_dev(raw: list, es: list | None, label: str, k: str, check=evalu.check) -> tuple:
    """(строки по вариантам на dev, выбранный вариант) — правило (24) на самом ряде ступени k."""
    assert_dev(raw)
    h, order = S.STAGES[k][0], S.cals(k)
    rows = [{"variant": v} | check(evalu.pair_L(raw, apply(v, raw, es, label, h)), h, "dev") for v in order]
    for r in rows:
        r["accepted"] = evalu.accepted(r)
    pick = choose({r["variant"]: r for r in rows}, order)
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows, pick


def r2(base: list, cand: list, h: int) -> tuple:
    """R2 карточки против основы: base, cand — кадры по зёрнам одного порядка (seed 42, 43, 44). (метрики `post.compare`, пройдена ли `post.r2_pass`)."""
    m = post.compare({s: b[KEYS] for s, b in zip(S.SEEDS, base)}, {s: c[KEYS] for s, c in zip(S.SEEDS, cand)}, h)
    return m, bool(post.r2_pass(m))
