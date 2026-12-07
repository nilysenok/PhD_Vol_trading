"""st29 (К9-Л2), Д5: ключ ячейки включает sha файла ряда опоры своей опоры и горизонта, связь и имя опоры — подмена ряда при том же остальном даёт промах кэша. Мутант: ключ без sha опоры — пойман.
Реестр ступеней: имена, горизонты, источники; sha файла ряда сверяется с записанным рядом."""
from __future__ import annotations

import shutil

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
from test_gl3v_xgbtik_st29_helpers import world  # noqa: F401  (фикстура world)

from models_v2.gl3v.xgbtik import st29_opora as OP, st29_stages as S, store

H5, YEAR = 5, 2019


def ctx(k="a" * 64, g="b" * 64) -> dict:
    return {"matrix": "m", "grid": "g", "code": "c", "cols": ["f0"], "opora": {f"{v}_h{h}": s for v, s in (("k", k), ("g", g)) for h in (1, 5, 22)}}


def test_key_misses_when_opora_series_replaced(tmp_path):
    k0, k1 = S.key(ctx(), "T26k_0", "AAA", H5, YEAR, tmp_path), S.key(ctx(k="c" * 64), "T26k_0", "AAA", H5, YEAR, tmp_path)
    assert k0 and k1 and k0 != k1
    rows = pd.DataFrame({"ticker": ["AAA"], "date": [pd.Timestamp("2019-01-09")], "yhat": [0.0]})
    store.save(rows, {"stage": "T26k_0", "ticker": "AAA", "h": H5, "year": YEAR}, k0, tmp_path)
    assert store.is_done("T26k_0", "AAA", H5, YEAR, k0, tmp_path) and not store.is_done("T26k_0", "AAA", H5, YEAR, k1, tmp_path)


def test_key_depends_only_on_own_opora_and_horizon(tmp_path):
    base = S.key(ctx(), "T26g_0", "AAA", H5, YEAR, tmp_path)
    assert S.key(ctx(k="z" * 64), "T26g_0", "AAA", H5, YEAR, tmp_path) == base  # чужая опора (k) ключ g не меняет
    assert S.key(ctx(g="z" * 64), "T26g_0", "AAA", H5, YEAR, tmp_path) != base
    c = ctx()
    c["opora"]["g_h22"] = "z" * 64
    assert S.key(c, "T26g_0", "AAA", H5, YEAR, tmp_path) == base and S.key(c, "T26g_0", "AAA", 22, YEAR, tmp_path) != S.key(ctx(), "T26g_0", "AAA", 22, YEAR, tmp_path)


def test_key_differs_by_opora_name_and_stage_with_same_sha(tmp_path):
    same = ctx(k="a" * 64, g="a" * 64)
    assert S.key(same, "T26k_0", "AAA", H5, YEAR, tmp_path) != S.key(same, "T26g_0", "AAA", H5, YEAR, tmp_path)


def test_mutant_key_without_opora_sha_is_caught(tmp_path):
    pkg = H.mutant(tmp_path, "st29_stages.py", '"opora_sha": ctx["opora"][f"{s}_h{h}"], ', "")
    m = H.mod(pkg, "st29_stages")
    assert m.key(ctx(), "T26k_0", "AAA", H5, YEAR, tmp_path) == m.key(ctx(k="c" * 64), "T26k_0", "AAA", H5, YEAR, tmp_path)  # мутант не различает ряды…
    assert S.key(ctx(), "T26k_0", "AAA", H5, YEAR, tmp_path) != S.key(ctx(k="c" * 64), "T26k_0", "AAA", H5, YEAR, tmp_path)  # …боевой код различает


def test_unready_inputs_give_no_key(tmp_path):
    assert S.key(ctx(), "T26kcu25", "AAA", H5, YEAR, tmp_path) is None  # источник (T12_26kc12) не готов
    assert S.key(ctx(), "T12_26kcv100", "AAA", H5, 2018, tmp_path) is None  # нет total_gain якоря Y−1
    with pytest.raises(KeyError):
        S.key(ctx(), "T25k12_5", "AAA", H5, YEAR, tmp_path)  # ступень круга 8 — не из st29


def test_registry_names_horizons_sources():
    assert S.ST29["T26k_0"]["hs"] == (1, 5, 22) and S.ST29["T26kq12_5"]["hs"] == S.ST29["T26kcv100_5"]["hs"] == (1, 5, 22) and S.ST29["T26gqu25"]["hs"] == (5, 22)
    assert S.ST29["T12_26mqv100"]["source"] == "T26mqv100_5" and S.ST29["T26kcu25"]["source"] == "T12_26kc12" and S.ST29["T12_26gc12"]["source"] == "T26gc12_5"
    assert S.link_of("T26k_0") == "q" and S.link_of("T26kc12_5") == "c" and S.opora_of("T12_26gqv100") == "g"
    assert S.stages_of_opora("k")[0] == "T26k_0" and len(S.stages_of_opora("k")) == 1 + 2 * 5 and set(S.stages_of_opora("g")) <= set(S.ST29)


def test_file_sha_checked_against_recorded(world, tmp_path):
    for p in world.root.glob("opora_p1_h5.*"):
        shutil.copy(p, tmp_path / p.name)
    assert OP.file_sha("k", H5, tmp_path) == store.sha_file(tmp_path / "opora_p1_h5.parquet")
    (tmp_path / "opora_p1_h5.sha256").write_text("0" * 64 + "  x\n")
    with pytest.raises(ValueError, match="sha256"):
        OP.file_sha("k", H5, tmp_path)
