"""Р8d-K1S: счёт K1s на реальных входах (чтение, без записи) — вложение, число строк слоя, отказ по построению, сторож регистрации, пересчёт рядов из файлов."""
import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1 import inp
from models_v2.gl3v.t4k1s import calc as CA, chk, dec, io as IO, ladder as LD, reg as RG, run as RUN


@pytest.fixture(scope="module")
def u22():
    return CA.compute(22, "dev", with_perm=False, with_refs=False, log=lambda *_: None)


@pytest.fixture(scope="module")
def u5():
    return CA.compute(5, "dev", with_perm=False, with_refs=False, log=lambda *_: None)


def _ser(u):
    return u["ser"] | {"B0": u["key"]["lb0"].to_numpy(float)}


def test_h22_no_rows_series_equals_base_bitwise_and_not_executed(u22):
    assert u22["n_rows"]["K1"] == 0 and not u22["executed"]
    lb0 = u22["key"]["lb0"].to_numpy(float)
    assert np.array_equal(u22["ser"]["K1"].view(np.int64), lb0.view(np.int64))
    x = dec.r1(22, u22["key"], _ser(u22), 0)
    assert not x["pass_card"] and not x["executed"] and "0 < 100" in x["reason_card"] and np.isnan(x["p_dm"])


def test_h5_99_rows_below_declared_threshold_not_executed_but_effect_shown(u5):
    assert u5["n_rows"]["K1"] == 99 and not u5["executed"]
    x = dec.r1(5, u5["key"], _ser(u5), 99)
    assert not x["pass_card"] and x["base_pass"] and abs(100 * x["adv"] - 5.34) < 0.01          # эффект проверяющего 5,34 %
    assert "порог 100 объявлен до счёта, не менялся" in x["reason_card"]


def test_h5_mutation_recommendation_date_instead_of_approval_changes_series(u5):
    old = CA.compute(5, "dev", with_perm=False, with_refs=False, log=lambda *_: None, approval=False)
    assert old["n_rows"]["K1"] == 118 and abs(old["scores"]["K1"]["m17"] - 0.33742) < 6e-5 and abs(u5["scores"]["K1"]["m17"] - 0.34168) < 6e-5
    assert old["scores"]["K1"]["m17"] != u5["scores"]["K1"]["m17"]                              # мутант различим на реальном dev


def test_h22_mutation_recommendation_date_gives_117_rows():
    old = CA.compute(22, "dev", with_perm=False, with_refs=False, log=lambda *_: None, approval=False)
    assert old["n_rows"]["K1"] == 117 and old["executed"]


def test_zero_rows_with_changed_series_refused(u22):
    s = _ser(u22)
    s["K1"] = s["K1"] + 1e-9
    with pytest.raises(ValueError):
        dec.r1(22, u22["key"], s, 0)


def test_h1_series_equal_closed_k1_bitwise():
    from models_v2.gl3v.t4k1 import io as IO0
    old, new = IO0.load_dev(1), IO.load_dev(1)
    assert np.array_equal(old["ser"]["K1"], new["ser"]["K1"]) and np.array_equal(old["g2"]["K1"], new["g2"]["K1"])


def test_embedding_empty_events_gives_base_bitwise():
    lb0 = inp.base_key(22, "HS22", "dev")["lb0"].to_numpy(float)
    assert CA.C0.embedding_ok(lb0) == 0.0


def test_guard_refuses_incomplete_registry(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False, pairs=LD.all_registered()[:-1])
    with pytest.raises(RUN.Refusal):
        RUN.guard(p)


def test_accepted_from_files_h1_yes_h5_h22_no():
    assert [RUN.accepted(h) for h in LD.HS] == [True, False, False]


@pytest.mark.parametrize("h", [22, 5])
def test_written_series_recomputed_from_inputs_and_registry_green(h):
    assert chk.check_dev(h) == []


def test_written_results_equal_d1_and_pairs_on_disk_registered():
    rows = reestr.read()
    mine = [r for r in rows if r["id"].startswith(RG.PREFIX)]
    assert sum(r["kind"] == "reg" and r["scope"] == "dev" for r in mine) == 30 and RG.n_own() == 30
    assert RG.check() == []
