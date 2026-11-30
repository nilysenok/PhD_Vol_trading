"""T2S5: вложение — база собственным движком (n_jobs = 2) равна записанным рядам базы решений побитно (h5, h22 — быстрая сверка зерна 42 шага 2017–2019; h1, все годы — по файлам `run control`)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2s5 import calc, lad, spec as S


def ref_frame(C, seed: int, years) -> pd.DataFrame:
    i = C.seeds.index(seed)
    d = pd.concat([pd.read_parquet(p) for p in [C.base_dev[i]] + ([C.base_add[i]] if C.base_add else [])], ignore_index=True)
    return d[d["date"].dt.year.isin(years)].sort_values(["date", "ticker"], ignore_index=True)


@pytest.mark.parametrize("h", [5, 22])
def test_base_equals_recorded_series_bitwise_seed_42(h):
    C = S.CASES[h]
    cx = calc.make_ctx(h)
    got = calc.series(cx, C.base_cfg, 42, (2017, 2018, 2019))[0].sort_values(["date", "ticker"], ignore_index=True)
    ref = ref_frame(C, 42, (2017, 2018, 2019))
    assert len(got) == len(ref) and np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())


def test_base_input_columns_equal_recorded_models_features():
    """Группа входов базы — те же столбцы, что у записанного ряда: h1 — 234 из 236 столбцов матрицы, h5 — 8 (HARJ_D0), h22 — один `rv_m0`."""
    assert [calc.n_inputs(S.BASE_CFG[h]) for h in S.HS] == [234, 8, 1]
    cx = calc.make_ctx(1)
    assert len(cx.cols) == 236 and cx.cols[-2:] == ["rv_w0", "rv_m0"] and calc.input_idx(cx, S.BASE_CFG[1]) == list(range(234))


@pytest.mark.parametrize("h", S.HS)
def test_control_files_exist_and_describe_base_models(h):
    """`run control H` пишет файл только при побитном совпадении: файл есть, моделей 3 зерна × число якорей, листья и деревья положительны."""
    C = S.CASES[h]
    md = json.loads(C.control_path().read_text())["models"]
    assert {m["seed"] for m in md} == {42, 43, 44} and len(md) == 3 * len({calc.anchor(y, C.base_cfg.refit) for y in range(2017, 2026)})
    assert all(m["leaves"] >= m["trees"] > 0 for m in md)
    cx = lad.complexity(C, "B")
    assert cx["features"] == calc.n_inputs(C.base_cfg) and cx["seeds"] == len(C.base_cfg.seeds) == 3
    rc = lad.complexity(C, "REC")  # действующая рекомендованная — по мета её рядов; зёрна и входы — из её спецификации
    assert rc["seeds"] == C.rec_seeds_n == len(C.rec_cfg.seeds) and rc["leaves_model"] > 0 and rc["features"] == calc.n_inputs(C.rec_cfg)


def test_mutation_other_depth_or_seed_differs_from_recorded_base():
    """Мутант «глубина или зерно не из спецификации»: иная глубина или иное зерно меняют ряд (проверка чувствительности сверки)."""
    from dataclasses import replace
    C = S.CASES[22]
    cx = calc.make_ctx(22)
    ref = ref_frame(C, 42, (2017,))["F"].to_numpy()
    for c, seed in ((replace(C.base_cfg, depth=2), 42), (C.base_cfg, 43)):
        got = calc.series(cx, c, seed, (2017,))[0].sort_values(["date", "ticker"], ignore_index=True)["F"].to_numpy()
        assert not np.array_equal(got, ref)
