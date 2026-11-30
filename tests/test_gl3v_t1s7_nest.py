"""T1S7 (вложение): ступень при снятом ограничении равна базе побитно. Основы читаются из архивных рядов (не пересчитываются и не перезаписываются):
h = 1 — `T1s5.Z.K1E1.KL0`, h = 5 — `T1c10.E1.KL0` (прогноз без КЛ). 17 групп свободных членов = 17 бумаг (fe) побитно. Мутанты: сломанный блок E1, сломанные метки групп — тест вложения падает."""
from __future__ import annotations

import inspect
import textwrap
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1s7 import calc as C, spec as S


def mutant(fn, old: str, new: str):
    src = textwrap.dedent(inspect.getsource(fn))
    assert old in src, f"в {fn.__name__} нет {old!r}"
    live = fn.__globals__

    class Ns(dict):
        def __missing__(self, key):
            return live[key]

    ns = Ns()
    exec(src.replace(old, new, 1), ns)  # noqa: S102
    return ns[fn.__name__]


def ref(name: str) -> pd.DataFrame:
    path = S.OUT / name
    if not path.exists():
        pytest.skip(f"нет архивного ряда {name}")
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def dev_panel():
    return C.panel("dev")


def same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return len(a) == len(b) and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in ("date", "ticker", "rv", "f", "tp"))


def test_h1_base_reproduces_archive_bitwise(dev_panel):
    assert same(C.series_of(S.base_spec(1), "dev", dev_panel), ref(S.BASE_FILES[1]["dev"]))


def test_h5_base_reproduces_archive_bitwise(dev_panel):
    sp = replace(S.base_spec(5), kls=("KL0",))
    assert same(C.series_of(sp, "dev", dev_panel), ref("T1c10.E1.KL0.dev.h5.parquet"))


def test_h5_17_groups_equal_individual_intercepts_bitwise(dev_panel):
    sp = replace(S.base_spec(5), kls=("KL0",))
    assert same(C.series_of(replace(sp, het="grp", ng=17), "dev", dev_panel), C.series_of(sp, "dev", dev_panel))


def test_h5_one_group_equals_pooled_intercept_to_solver_tolerance(dev_panel):
    """Одна группа (lstsq с одним дамми) и общий свободный член (sklearn) — разные решатели: совпадение не побитное, допуск 1e-12 (измерено 3e-14), заявлен заранее."""
    sp = replace(S.base_spec(5), kls=("KL0",))
    a, b = (C.series_of(x, "dev", dev_panel) for x in (replace(sp, het="grp", ng=1), replace(sp, het="pool")))
    assert len(a) == len(b) and np.array_equal(a["date"].to_numpy(), b["date"].to_numpy()) and np.allclose(a["f"].to_numpy(), b["f"].to_numpy(), rtol=1e-12, atol=0)
    c = C.series_of(replace(sp, het="grp", ng=2), "dev", dev_panel)
    assert not np.allclose(c["f"].to_numpy(), b["f"].to_numpy(), rtol=1e-6, atol=0)  # две группы — уже не общий член


def test_released_constraint_nests_e2_in_base_not_equal_to_it(dev_panel):
    """E2 — ограничение β_d = β_wm: не равен базе (иначе ограничение пустое); база — архивный ряд."""
    e2 = C.series_of(replace(S.build(1, "E2")), "dev", dev_panel)
    assert not np.array_equal(e2["f"].to_numpy(), ref(S.BASE_FILES[1]["dev"])["f"].to_numpy())


def test_mutant_broken_e1_block_is_caught_by_nesting(monkeypatch, dev_panel):
    bad = mutant(C.x_of, "B = C5.combine_wm(X, REGS)", "B = np.column_stack([X[:, 0], X[:, 1], X[:, 3]])")  # w вместо w + m
    monkeypatch.setattr(C, "x_of", bad)
    assert not same(C.series_of(S.base_spec(1), "dev", dev_panel), ref(S.BASE_FILES[1]["dev"]))


def test_mutant_group_labels_break_17_groups_equal_fe(monkeypatch, dev_panel):
    sp = replace(S.base_spec(5), kls=("KL0",), het="grp", ng=17)
    bad = mutant(C.groups, "lab = str(min(t[part]))", "lab = str(part[0] % 5)")  # метка не бумага
    monkeypatch.setattr(C, "groups", bad)
    assert not same(C.series_of(sp, "dev", dev_panel), C.series_of(replace(sp, het="fe", ng=0), "dev", dev_panel))
