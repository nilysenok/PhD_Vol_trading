"""L13: l7_ocenka.sravnenie_parametrov по известному ответу — совпадающие, частично совпадающие и полностью разные наборы параметров,
позиции с дырой. «Общих параметров» — пересечение наборов (не объединение); порядок параметров в наборе не важен."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]
import l7_ocenka as O  # noqa: E402

V0 = [{"a": 1}, {"a": 2}, {"a": 3}]
DATY = list(pd.to_datetime(["2022-03-01", "2022-03-02"]))
TIKERY = ["T1", "T2", "T3"]


def _dannye(nabory, pozicii):
    """nabory/pozicii — {тикер: набор / позиции на две даты (None — строки нет)} для V1–V3 (одинаково); V0 — набор V0 и позиция 1 на обе даты."""
    prm = [{"variant": v, "strategy": "S5_x", "ticker": t, "test_year": 2022, "parametry_json": json.dumps(n)}
           for v, ns in (("V0", {t: V0 for t in TIKERY}), *((x, nabory) for x in ("V1", "V2", "V3"))) for t, n in ns.items()]
    poz = [{"variant": v, "strategy": "S5_x", "ticker": t, "test_year": 2022, "date": d, "position": p}
           for v, ps in (("V0", {t: [1.0, 1.0] for t in TIKERY}), *((x, pozicii) for x in ("V1", "V2", "V3"))) for t, pp in ps.items()
           for d, p in zip(DATY, pp) if p is not None]
    return pd.DataFrame(prm), pd.DataFrame(poz)


def _stroka(otvet, v="V1", god=2022):
    r = otvet[(otvet["variant"] == v) & (otvet["god"] == god)]
    assert len(r) == 1
    return r.iloc[0]


POZ0 = {t: [1.0, 1.0] for t in TIKERY}


def test_l7_sravnenie_chastichno_izvestnyj_otvet():
    """T1 — тот же набор в другом порядке; T2 — два общих из трёх; T3 — ни одного общего. Позиции: T2 — нуль на второй дате, у T3 строки нет."""
    nab = {"T1": V0[::-1], "T2": [{"a": 1}, {"a": 2}, {"a": 9}], "T3": [{"a": 7}, {"a": 8}, {"a": 9}]}
    poz = {"T1": [1.0, 1.0], "T2": [1.0, 0.0], "T3": [1.0, None]}
    o = O.sravnenie_parametrov(*_dannye(nab, poz))
    assert len(o) == 3 * 2 and set(o["strategiya"]) == {"S5"} and set(o["god"]) == {2022, "все"}  # V1–V3 × (год, «все»)
    for god in (2022, "все"):
        r = _stroka(o, god=god)
        assert (r["kluchej"], r["nabor_otlichaetsya"], r["pozicii_otlichayutsya"]) == (3, 2, 2)
        assert r["srednee_peresechenie_iz_10"] == pytest.approx((3 + 2 + 0) / 3, abs=1e-3)  # объединение дало бы (3 + 4 + 6) / 3 = 4,333
    assert _stroka(o, "V3")["nabor_otlichaetsya"] == 2  # V2 и V3 считаются так же, как V1


def test_l7_sravnenie_sovpadayut_nabory_i_pozicii():
    o = O.sravnenie_parametrov(*_dannye({"T1": V0, "T2": V0[::-1], "T3": [V0[1], V0[2], V0[0]]}, POZ0))
    r = _stroka(o)
    assert (r["nabor_otlichaetsya"], r["pozicii_otlichayutsya"], r["srednee_peresechenie_iz_10"]) == (0, 0, 3.0)


def test_l7_sravnenie_polnostyu_raznye_nabory():
    raznye = {t: [{"a": 10 * i + k} for k in range(3)] for i, t in enumerate(TIKERY, 1)}
    r = _stroka(O.sravnenie_parametrov(*_dannye(raznye, POZ0)))
    assert (r["nabor_otlichaetsya"], r["pozicii_otlichayutsya"], r["srednee_peresechenie_iz_10"]) == (3, 0, 0.0)
