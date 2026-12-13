"""UPR11 G1: базы воспроизводятся движком листа побитно (вложение), а не «похожи». Мутант: подмена спецификации базы / лишний член в блоке RV — ряд расходится с сохранённым."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.upr11 import harj, lad, spec as S
from models_v2.gl3v.upr8 import evalr as E

R = S.ROOT / "data/regen/gl3v"
RAW_DEV = {"HJ1": "T1/T1s5.Z.K1E1.KL0.dev.h1.parquet", "HJ5": "T1/T1S7.h5.Z.E2P6.KL0.dev.parquet"}


def same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return len(a) == len(b) and (a["date"].to_numpy() == b["date"].to_numpy()).all() and (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all() and np.array_equal(a["f"].to_numpy(), b["f"].to_numpy())


@pytest.mark.parametrize("cell", sorted(RAW_DEV))
def test_base_raw_dev_equals_saved_series_bitwise(cell):
    assert same(harj.series_of(S.BASE[cell], "dev"), pd.read_parquet(R / RAW_DEV[cell]))


@pytest.mark.parametrize("cell", sorted(RAW_DEV))
def test_base_final_dev_and_full_equal_saved_series_bitwise(cell):
    """С КЛ базы (h1 — КЛ0 внутри модели, h5 — КЛ1 по правилу (24)): итоговые кадры dev и full равны рядам, из которых считаны числа базы."""
    h, cfg = S.cell_h(cell), S.BASE[cell]
    pick, _, fin = lad.kl_pick(harj.series_of(cfg, "dev"), h, S.kls_of(cfg))
    assert pick == S.BASE_KL[cell]
    assert same(fin, E.ref_frames(cell, "base")[0])
    assert same(E.kl_of_full(cell, harj.series_of(cfg, "full"), pick)[0], E.ref_frames(cell, "base", "full")[0])


def test_mutation_extra_regressor_breaks_nesting():
    """Мутант: у базы h1 вместо (d, w + m) стоят (d, w) — ряд обязан разойтись с сохранённым."""
    s = harj.series_of(replace(S.BASE["HJ1"], rv="d_w"), "dev")
    assert not same(s, pd.read_parquet(R / RAW_DEV["HJ1"]))


def test_base_specs_match_fix_manifests():
    """Спецификации баз — те, что названы в манифестах FIX: файлы рядов баз перечислены в `FIX_h1.json` / `FIX_h5.json`."""
    for h, name in ((1, "T1s5.Z.K1E1.KL0.dev.h1.parquet"), (5, "T1S7.h5.Z.E2P6.KL1.dev.parquet")):
        assert name in (S.ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text()
    assert S.BASE["HJ1"].k == 2 and S.BASE["HJ1"].sig and S.BASE["HJ1"].het == "pool" and S.BASE["HJ1"].rv == "d_wm"
    assert S.BASE["HJ5"].k == 1 and S.BASE["HJ5"].ng == 6 and S.BASE["HJ5"].het == "grp" and S.BASE["HJ5"].rv == "sum"
