"""Р4-T2019H, гейт Y4: резерв h5, h22 — побитная копия ряда модели теста 2019 с подписью «резерв = <модель>» (47), (63)."""
import hashlib

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2019 import hyb, run, spec
from models_v2.gl3v.t4c4 import t2019h

C4_FULL = spec.ROOT / "docs/otchety/gl3v/T4/C4/C4_FULL.md"


@pytest.fixture(scope="module", autouse=True)
def _real_registry_guard():
    before = hashlib.sha256(reestr.REESTR.read_bytes()).hexdigest()
    yield
    assert hashlib.sha256(reestr.REESTR.read_bytes()).hexdigest() == before, "тест листа T2019H изменил боевой REESTR.csv"


@pytest.fixture(scope="module")
def computed(tmp_path_factory):
    reg = tmp_path_factory.mktemp("res") / "R.csv"
    run.register(reg)
    return run.compute(reg)


def test_reserve_series_bitwise_equal_to_source_model(computed):
    _, frames = computed
    for h, (sid, _) in spec.res_src().items():  # id точной версии — из манифеста выпуска
        res = run.series_2019(frames[(spec.RES_ID, h)])
        assert t2019h.reserve_ok(res, run.series_2019(frames[(sid, h)]))
        assert t2019h.reserve_ok(res, pd.read_parquet(spec.OUT_DATA / f"{sid}_h{h}.parquet"))  # и с рядом, записанным листом T2019


def test_mutation_reserve_not_bitwise_is_caught(computed):
    _, frames = computed
    src = run.series_2019(frames[("T2019.HARC.both", 5)])
    for bad in (src.assign(f_s0=src["f_s0"] * (1 + 1e-12)), src.iloc[::-1].reset_index(drop=True), src.assign(f_s0=src["f_s0"].astype("float32"))):
        assert not t2019h.reserve_ok(bad, src)
    assert not t2019h.reserve_ok(run.series_2019(frames[(spec.res_src()[22][0], 22)]).assign(ticker="X"), src)


def test_reserve_rows_signature_numbers_and_wiring(computed):
    rows, _ = computed
    by = {(r["id"], r["h"]): r for r in rows}
    for h, name in ((5, "HAR-C"), (22, "LightGBM")):
        r, s = by[(spec.RES_ID, h)], by[(spec.res_src()[h][0], h)]
        assert r["series_id"] == f"резерв = {name}" and r["tag"] == "res" and r["n"] == 4284 and r["version"] == f"резерв = {name}"
        assert (r["qlike_pool"], r["qlike_m17"]) == (s["qlike_pool"], s["qlike_m17"])  # числа резерва = числа модели побитно
    assert spec.RES_SRC == t2019h.RESERVE
    text = C4_FULL.read_text(encoding="utf-8")  # (63): итог гибрида цикла 4
    assert "резерв = HAR-C (B0 = H" in text and "резерв = LightGBM (B0 = L" in text


def test_reserve_notes_say_not_in_achievement_and_hybrid_row_has_caveat(computed):
    from models_v2.gl3v.t2019 import render
    rows, _ = computed
    g = {r["h"]: r for r in rows if r["model"] == "Гибрид"}  # `compute` возвращает строки CSV (render.build_rows)
    assert set(g) == {1, 5, 22} and all(g[h]["tag"] == "res" and "не входит" in g[h]["note"] for h in (5, 22))
    assert "(58)" in g[1]["note"] and "(58)" in render.HEAD and "ряд не из полной выборки" in render.HEAD


def test_mutation_wrong_reserve_source_is_refused(computed):
    rows, frames = computed
    by = {(r["id"], r["h"]): r for r in rows}
    u = next(x for x in spec.hyb_units() if x["h"] == 22)
    with pytest.raises(ValueError, match="не совпала с \\(63\\)"):
        hyb.res_row({**u, "res_id": "T2019.HARC.both", "res_name": "HAR-C"}, by, frames)
    with pytest.raises(ValueError, match="нет ряда-источника"):
        hyb.res_row(u, {}, frames)
