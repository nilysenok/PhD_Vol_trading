"""st32 (К10-Л2): ряд опоры по имени и начальное приближение деревьев. Известный ответ: `bm` = `opora` ряда побитно (связь круга 8, без сдвига), порядок строк панели сохранён; строка панели без пары в ряду и
дубль ключа — ошибка; имя опоры → модуль ряда (p1, p2 — st25; g, m — st28; 13 имён круга 10 — st31); sha ряда сверяется с записанным. Мутанты: сдвиг в начальном приближении; пара строк теряется молча."""
from __future__ import annotations

import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st32_helpers import ryad, world  # noqa: F401  (фикстура world)

from models_v2.gl3v.xgbtik import st25_ryad as R, st32_opora as OP, store

H5 = 5


@pytest.mark.parametrize("h", [1, 5, 22])
def test_bm_equals_opora_bitwise_and_panel_order_kept(world, h):
    f = world.full[h]
    np.testing.assert_array_equal(f["bm"].to_numpy(), f["opora"].to_numpy())  # NaN на тех же местах — assert_array_equal их считает равными
    np.testing.assert_array_equal(f["opora"].to_numpy(), ryad(world, h).reindex(pd.MultiIndex.from_frame(f[["ticker", "date"]])).to_numpy())
    assert f["ticker"].tolist() == world.panel["ticker"].tolist() and f["date"].tolist() == world.panel["date"].tolist() and f["opora"].notna().sum() > 0


def test_shift_in_bm_would_break_equality(world):
    f = world.full[H5].copy()
    f["bm"] = f["opora"] + 0.3  # мутант: начальное приближение со сдвигом (как связь c круга 9)
    assert not np.array_equal(f["bm"].to_numpy(), f["opora"].to_numpy(), equal_nan=True)


def _copy_root(world, tmp_path):
    for p in world.root.glob(f"opora_p1_h{H5}.*"):
        shutil.copy(p, tmp_path / p.name)


def _rewrite(tmp_path, frame: pd.DataFrame) -> None:
    f = tmp_path / f"opora_p1_h{H5}.parquet"
    frame.to_parquet(f, index=False)
    (tmp_path / f"opora_p1_h{H5}.sha256").write_text(f"{store.sha_file(f)}  {f.name}\n")


def test_row_without_pair_and_duplicate_key_raise(world, tmp_path):
    _copy_root(world, tmp_path)
    full = R.load_opora("p1", H5, tmp_path)
    _rewrite(tmp_path, full.iloc[1:])  # потеряна первая строка панели
    with pytest.raises(ValueError, match="без пары"):
        OP.prepare(world.panel, world.comps, "p1", H5, tmp_path)
    _rewrite(tmp_path, pd.concat([full, full.iloc[:1]], ignore_index=True))
    with pytest.raises(ValueError, match="дубли"):
        OP.prepare(world.panel, world.comps, "p1", H5, tmp_path)


def test_file_sha_checked_against_recorded(world, tmp_path):
    _copy_root(world, tmp_path)
    assert OP.file_sha("p1", H5, tmp_path) == store.sha_file(tmp_path / f"opora_p1_h{H5}.parquet")
    (tmp_path / f"opora_p1_h{H5}.sha256").write_text("0" * 64 + "  x\n")
    with pytest.raises(ValueError, match="sha256"):
        OP.file_sha("p1", H5, tmp_path)


def test_names_and_dispatch(monkeypatch):
    assert len(OP.OPORY) == 13 and OP.OPORY[-1] == "st" and len(set(OP.OPORY12)) == 12
    assert {"l062k", "lseg", "lp62g", "lpek"} <= set(OP.OPORY12) and all(n.startswith("l") for n in OP.OPORY12)
    calls = []
    fake = SimpleNamespace(load_opora=lambda name, h, root=None: calls.append((name, h, root)) or pd.DataFrame(), __name__="fake_st31")
    monkeypatch.setitem(sys.modules, "models_v2.gl3v.xgbtik.st31_ryad", fake)
    OP.load_opora("lp62g", 5)
    OP.load_opora("st", 22, "корень")
    assert calls == [("lp62g", 5, None), ("st", 22, "корень")]
    assert OP._mod("p1") is R and OP._mod("p2") is R and OP._mod("g").__name__.endswith("st28_ryad") and OP._mod("lp62g") is fake
    with pytest.raises(ValueError, match="опора"):
        OP.load_opora("lp62x", 5)
