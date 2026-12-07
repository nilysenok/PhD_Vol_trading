"""st27 (К8-Л3), Д5: ключ ячейки включает sha файла ряда опоры своего варианта — подмена ряда при том же остальном даёт промах кэша. Мутант: ключ без sha опоры — пойман (ключи не различаются)."""
from __future__ import annotations

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import st27_stages as S, store

H5, YEAR = 5, 2019


def ctx(p1="a" * 64, p2="b" * 64) -> dict:
    return {"matrix": "m", "grid": "g", "code": "c", "cols": ["f0"], "opora": {f"{v}_h{h}": s for v, s in (("p1", p1), ("p2", p2)) for h in (1, 5, 22)}}


def test_key_misses_when_opora_series_replaced(tmp_path):
    k0, k1 = S.key(ctx(), "T25k_0", "AAA", H5, YEAR, tmp_path), S.key(ctx(p1="c" * 64), "T25k_0", "AAA", H5, YEAR, tmp_path)
    assert k0 and k1 and k0 != k1
    rows = pd.DataFrame({"ticker": ["AAA"], "date": [pd.Timestamp("2019-01-09")], "yhat": [0.0]})
    store.save(rows, {"stage": "T25k_0", "ticker": "AAA", "h": H5, "year": YEAR}, k0, tmp_path)
    assert store.is_done("T25k_0", "AAA", H5, YEAR, k0, tmp_path) and not store.is_done("T25k_0", "AAA", H5, YEAR, k1, tmp_path)


def test_key_depends_only_on_own_variant_and_horizon(tmp_path):
    base = S.key(ctx(), "T25kp_0", "AAA", H5, YEAR, tmp_path)
    assert S.key(ctx(p1="z" * 64), "T25kp_0", "AAA", H5, YEAR, tmp_path) == base  # чужой вариант (p1) ключ kp не меняет
    assert S.key(ctx(p2="z" * 64), "T25kp_0", "AAA", H5, YEAR, tmp_path) != base
    c = ctx()
    c["opora"]["p2_h22"] = "z" * 64
    assert S.key(c, "T25kp_0", "AAA", H5, YEAR, tmp_path) == base and S.key(c, "T25kp_0", "AAA", 22, YEAR, tmp_path) != S.key(ctx(), "T25kp_0", "AAA", 22, YEAR, tmp_path)


def test_mutant_key_without_opora_sha_is_caught(tmp_path):
    pkg = H.mutant(tmp_path, "st27_stages.py", '"opora_sha": ctx["opora"][f"{variant_of(stage)}_h{h}"], ', "")
    m = H.mod(pkg, "st27_stages")
    assert m.key(ctx(), "T25k_0", "AAA", H5, YEAR, tmp_path) == m.key(ctx(p1="c" * 64), "T25k_0", "AAA", H5, YEAR, tmp_path)  # мутант не различает — ловится выше
    assert S.key(ctx(), "T25k_0", "AAA", H5, YEAR, tmp_path) != S.key(ctx(p1="c" * 64), "T25k_0", "AAA", H5, YEAR, tmp_path)


def test_unready_inputs_give_no_key(tmp_path):
    assert S.key(ctx(), "T25ku25", "AAA", H5, YEAR, tmp_path) is None  # источник (T12_25k12) не готов
    assert S.key(ctx(), "T12_25kv100", "AAA", H5, 2018, tmp_path) is None  # нет total_gain якоря Y−1
    with pytest.raises(KeyError):
        S.key(ctx(), "T18gp12_5", "AAA", H5, YEAR, tmp_path)  # прежняя ступень не из st27
