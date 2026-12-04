"""HARJ-POD на настоящих данных проекта (read-only): карточка круга 6 равна спецификациям клеток круга 5; движок воспроизводит готовые ряды K3.S1 (логарифмы), K5.k1-N-W6 и K5.k5-W6 (dev и full, три горизонта)
до 1e-9 и тест 2019 K5.k1-N-W6 отдельным прогоном — ряды пакета ITOG; мутант «окно 6 лет считается как 5» воспроизведение ломает. Ничего не пишет."""
from __future__ import annotations

import functools

import pandas as pd
import pytest

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_kontrol as KC
from models_v2.gl3v.harj_k5 import k5_spec as S5
from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_shagi as SH, pd_spec as S
from models_v2.gl3v.t1 import feat
from tests.s_harj_pod_kit import killed, load_mutant

IDS6 = ["K5.k5-W6", "K5.k5-N-W6", "K5.k1-W5", "K5.k1-W6", "K5.k1-N-W5", "K5.k1-N-W6"]


def test_card_k6_cells_equal_k5_specs():
    cells = S.read_cells(6)
    assert [c.id for c in cells] == IDS6
    for c in cells:
        s = S5.BY_ID[c.id]
        assert (c.lam, c.nov, c.okno_let, c.pereocenka, c.istochnik) == (0.5, s.nov, float(s.window), 12, "K5") and c.nj == s.nj
        assert c.jcols == (tuple(feat.JB) if s.nj == 5 else ("jump",)) and c.param == s.param
    assert len(S.pairs(cells)) == 18 and all(i.endswith(".T2019") for i, _ in S.pairs(cells))  # у клеток с готовыми рядами — только пары теста 2019


@functools.lru_cache(maxsize=1)
def panels():
    try:
        return {sc: D.load_panel(sc) for sc in ("dev", "full")}
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"панель проекта недоступна: {e}")


def cells3() -> list:
    return SH.controls([])


def check_reproduces(mod) -> None:
    for c in cells3():
        for h in S.HORIZONS:
            for sc in ("dev", "full"):
                fr, _ = mod.forecast(panels()[sc], c, h, sc)
                r = KC.compare(fr, pd.read_parquet(S.series_path(c, h, sc, 6)))
                assert r["ok"], f"{c.id} h{h} {sc}: {r}"


def test_engine_reproduces_prior_series_to_1e9():
    assert [c.id for c in cells3()] == ["K3.S1", "K5.k1-N-W6", "K5.k5-W6"]
    check_reproduces(E)


def test_test2019_equals_itog_series():
    c = next(c for c in cells3() if c.id == "K5.k1-N-W6")
    for h in S.HORIZONS:
        fr, _ = E.run_test(panels()["full"], c, h)
        assert KC.compare(fr, pd.read_parquet(str(SH.ITOG_T2019).format(h=h)))["ok"]


def test_mutant_window_6_counted_as_5_breaks_reproduction():
    m = load_mutant("models_v2.gl3v.harj_pod.pd_dvizhok", "months=12 + int(round(12 * c.okno_let))", "months=12 + int(round(12 * (c.okno_let - 1)))", "w5")
    assert killed(check_reproduces, m)
