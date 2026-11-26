"""Ветка «толкование 2 для A6» (медиана F / медиана RV, № 213) поверх готовой ревизии r2: X6b принята над X4a, дальше X5 над X6b
(победитель — по pass_alt), FREEZE и контроли K-a, K-v, K-b на получившейся спецификации. ids с суффиксом `.r2a`, решения — в
decisions_h<h>.r2a.json. Нужны готовые ряды `T2-X4a.r2`, `T2-X6b.r2` и решения r2. CLI: python3 -m models_v2.gl3v.t2.alt_a6 --h 5.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from models_v2.gl3v.t2 import chain, extras, store
from models_v2.gl3v.t2.spec import SEEDS, Spec


def run(h: int) -> None:
    base = chain.Chain(h, "r2")
    x6 = base.dec["X6"]["winner_alt_a6"]
    if x6 != "X6b":
        raise SystemExit(f"h={h}: при толковании 2 X6b не принята ({x6}) — ветка не нужна")
    assert base.dec["FREEZE"]["last_id"] == "X4a.r2", base.dec["FREEZE"]["last_id"]
    sp4 = Spec(**base.dec["FREEZE"]["spec"])  # спецификация X4a.r2
    ch = chain.Chain(h, "r2a")
    ch.ctx(sp4)
    sp6 = replace(sp4, target="avg")
    ser6 = {s: store.load("T2-X6b.r2", h, s, ch.keys) for s in SEEDS}
    ch.dec["X6"] = {**base.dec["X6"], "winner": "X6b (толкование 2)"}
    sp, ser, sid = ch.stage_x5(sp6, ser6, "X6b.r2")
    w = ch.dec["X5"]["winner_alt_a6"]  # по pass_alt; основное решение primary записано рядом
    if w:
        sp, ser, sid = replace(sp6, level=w), None, f"X5-{w}.r2a"
    else:
        sp, ser, sid = sp6, ser6, "X6b.r2"
    ch.freeze(sp, sid)
    ser = ser or {s: store.load(f"T2-{sid}", h, s, ch.keys) for s in SEEDS}
    extras.run_ka(ch, ser)
    extras.run_kv(ch, sp, ser)
    extras.run_kb(ch, sp, f"T2-{sid}", ser)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True)
    run(ap.parse_args().h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
