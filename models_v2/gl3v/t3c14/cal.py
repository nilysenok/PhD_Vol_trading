"""T3, цикл C14: калибровка на собственном ряде ступени (24), (37) — K1p (по ES-остаткам шага Y−1), КЛ1…КЛ6b (по закрытым парам) — и R2 против основы.

Функции применения, выбора и R2 — закрытый `t3c12.cal` (тот же код, что у C10/C12); здесь только строки (24) по списку C14 и контроль границы dev. Выбор — на строгом dev (t⁺ ≤ 31.12.2021):
кадры с t⁺ позже — отказ до счёта. Выбор не читает full; применение выбранной КЛ к full — по записи решения.
"""
from __future__ import annotations

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t3c12 import cal as c12
from models_v2.gl3v.t3c14 import spec as S

KEYS, CUT_DEV = c12.KEYS, c12.CUT_DEV
read, assert_dev, apply, final_frames, choose, r2 = c12.read, c12.assert_dev, c12.apply, c12.final_frames, c12.choose, c12.r2


def rows_dev(raw: list, es: list, label: str, check=evalu.check) -> tuple:
    """(строки по вариантам на dev, выбранный) — правило (24) на самом ряде ступени."""
    assert_dev(raw)
    rows = [{"variant": v} | check(evalu.pair_L(raw, apply(v, raw, es, label, S.H)), S.H, "dev") for v in S.CALS]
    for r in rows:
        r["accepted"] = evalu.accepted(r)
    pick = choose({r["variant"]: r for r in rows}, S.CALS)
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows, pick
