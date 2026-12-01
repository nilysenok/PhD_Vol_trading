"""Р8d-K1S: семейства значимости K1s — A, B (основное: гибрид + K1s против модели + K1s), C (без K1), справочные M и D; Холм по m = 3; мутанты «B с моделью без K1», Холм по m = 1."""
import numpy as np
import pytest

from models_v2.gl3v.t4k1s import io as IO, repfull as RF


@pytest.fixture(scope="module")
def df():
    return RF.table()


def _row(df, fam, w):
    r = df[(df["family"] == fam) & (df["window"] == w) & (df["h"] == 1)]
    assert len(r) == 1
    return r.iloc[0]


def test_declared_pairs_and_validate_ok():
    RF.validate_pairs()
    assert RF.PAIRS["B"] == ("K1", "MK") and RF.PAIRS["C"] == ("B0", "M") and RF.PAIRS["M"] == ("K1", "M")
    assert "не цитировать как превосходство" in RF.FAM["M"][1]


@pytest.mark.parametrize("mut", [dict(B=("K1", "M")), dict(C=("B0", "MK")), dict(B=("MK", "M")), dict(A=("K1", "M"))])
def test_mutation_main_family_with_unequal_k1_state_caught(monkeypatch, mut):
    monkeypatch.setattr(RF, "PAIRS", RF.PAIRS | mut)
    with pytest.raises(RF.FamilyError):
        RF.validate_pairs()
    with pytest.raises(RF.FamilyError):
        RF.rows()                                                                 # до расчёта: ни одна строка не посчитана


def test_layer_state_of_real_frames_and_mutation_swapped_model_caught():
    u = IO.load_full(1, "LGBM")
    F = RF.frames(u)
    RF.check_layer_state(F, u["g2"])
    F["MK"] = F["M"]                                                              # мутант: «модель + K1s» без слоя
    with pytest.raises(RF.FamilyError):
        RF.check_layer_state(F, u["g2"])


def test_family_sides_consistent_across_families(df):
    for w in ("full", "2022-2025"):
        a, b, c, m, d = (_row(df, k, w) for k in "ABCMD")
        assert a["m17_new"] == b["m17_new"] == m["m17_new"]                       # одно и то же «гибрид + K1s»
        assert b["m17_base"] == d["m17_new"]                                      # модель + K1s
        assert a["m17_base"] == c["m17_new"]                                      # база гибрида без K1
        assert c["m17_base"] == d["m17_base"] == m["m17_base"]                    # модель без K1
        assert b["delta_pct"] < m["delta_pct"]                                    # справочное M завышает превосходство гибрида (смешивает эффект K1)


def test_holm_by_declared_m3_not_by_rows_and_mutation_m1_caught(df):
    for fam in "ABCMD":
        for w in ("full", "2022-2025"):
            r = _row(df, fam, w)
            assert r["p_holm"] == pytest.approx(min(1.0, 3 * r["p1"]))            # m = 3 объявлено; строк в семействе 1
            assert r["p_boot_holm"] == pytest.approx(min(1.0, 3 * r["p_boot"]))
    r = _row(df, "B", "full")
    assert r["p_holm"] != pytest.approx(r["p1"])                                  # мутант m = числу строк (1) дал бы p Холма = p DM


def test_known_values_of_family_b_h1_full(df):
    r = _row(df, "B", "full")
    assert r["T"] == 2325 and abs(r["m17_new"] - 0.30912) < 6e-5 and abs(r["delta_pct"] - 6.11) < 0.02      # VERIFY_K1: 6,11 %, p DM 0,013
    assert 0.010 < r["p1"] < 0.016 and r["status"] != "подтверждена по принятому критерию"


def test_only_accepted_h_in_full_and_no_k1_full_for_h5_h22():
    assert sorted(RF.names()) == [1]
    assert not IO.path_of(5, "K1", "full").exists() and not IO.path_of(22, "K1", "full").exists()
