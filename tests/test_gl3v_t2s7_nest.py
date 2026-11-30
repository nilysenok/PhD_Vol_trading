"""T2S7: вложение — движок листа на спецификации базы (потолок 51) равен записанным рядам `T2S4.D3` (три зерна) побитно, зерно 42 — ряду `T2S4.Kc`; кандидаты отличаются от базы только потолком."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2 import steps
from models_v2.gl3v.t2s6 import calc
from models_v2.gl3v.t2s7 import spec as S


def test_recorded_kc_seed_42_is_bitwise_the_d3_seed_42_file():
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    assert sha(S.KC_FILE) == sha(S.BASE_FILES[0])


@pytest.mark.parametrize("i", (0, 1, 2))
def test_base_equals_recorded_d3_series_bitwise_2017_2019(i):
    cx = calc.make_ctx(22)
    seed = S.SEEDS[i]
    got = calc.series(cx, S.BASE_CFG, seed, (2017, 2018, 2019))[0].sort_values(["date", "ticker"], ignore_index=True)
    ref = pd.read_parquet(S.BASE_FILES[i])
    ref = ref[ref["date"].dt.year.isin((2017, 2018, 2019))].sort_values(["date", "ticker"], ignore_index=True)
    assert len(got) == len(ref) and np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())
    assert set(got["trees"]) == {51}  # у базы ES всегда выбирает потолок 51


def test_candidates_differ_from_base_only_in_cap_and_keep_seeds_and_hp():
    for k, (dim, _, ch) in S.CAND.items():
        diff = [f for f in asdict(S.BASE_CFG) if getattr(S.C.cfg_of(k), f) != getattr(S.BASE_CFG, f)]
        assert diff == ["cap"] and set(ch) == {"cap"} and dim == "CAP", (k, diff)
        assert S.C.cfg_of(k).seeds == S.SEEDS == (42, 43, 44) and calc.hp_of(S.C.cfg_of(k)) == calc.hp_of(S.BASE_CFG)
    assert [S.CAND[k][2]["cap"] for k in S.ORDER] == [80, 120] and S.BASE_CFG.cap == 51 and S.REC_CFG.seeds == (42,)


def test_base_hp_equal_dissertation_hp_with_depth_3():
    assert calc.hp_of(S.BASE_CFG) == {**steps.hp_json(22), "max_depth": 3, "n_jobs": calc.NJOBS}


def test_control_file_describes_base_models():
    """`run control` пишет файл только при побитном совпадении с D3 и Kc: три зерна × пять якорей, 51 дерево на каждом."""
    p = S.C.control_path()
    assert p.exists(), "run control ещё не выполнялся"
    md = json.loads(p.read_text())["models"]
    assert len(md) == 15 and {m["seed"] for m in md} == set(S.SEEDS) and all(m["trees"] == 51 and m["leaves"] > 0 for m in md)
