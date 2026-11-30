"""Р4-T4C4a: гибрид h1 на ключах FIX (`t4c4.h1k`) — ворота (4 пары до счёта, B0 = L, цепочка C2), чувствительность t⁺ ≤ 2025-12-31, сверка с прежним расчётом, запись только в новые файлы.

Мутации: чувствительность по дате вместо t⁺; сверка с прежним расчётом без выравнивания по ключам; запись результата при расхождении PIT; ворота без проверки B0.
Реестр — временный файл; боевой не пишется.
"""
import pickle

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c2 import chan as C2
from tests.gl3v_t4c4_helpers import caught, mutant, real

H1K, REG = real("h1k"), real("reg")


RED_R8_2 = pytest.mark.xfail(strict=True, reason="дефект кода: h1k.gate читает живой FIX через chan.check_versions, нужен fixarch.check_versions (RED_R8.md № 2); снять метку после исправления")


@RED_R8_2
def test_gate_requires_four_pairs_before_count_and_same_params(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    with pytest.raises(C2.NotFrozen, match="не зарегистрировано"):
        H1K.gate(p)
    REG.register_k(path=p, dry=False)
    H1K.gate(p)
    monkeypatch.setattr(REG, "k_code_sha", lambda: "0" * 64)
    with pytest.raises(C2.NotFrozen, match="изменены"):
        H1K.gate(p)


@RED_R8_2
def test_gate_refuses_when_b0_is_not_l_or_chain_is_other(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    REG.register_k(path=p, dry=False)
    vers = H1K.CH.check_versions(1)
    swapped = {**vers, "H": {**vers["H"], "m17_dev": 0.1}}
    monkeypatch.setattr(H1K.CH, "check_versions", lambda h: swapped)
    with pytest.raises(C2.NotFrozen, match="B0"):
        H1K.gate(p)
    monkeypatch.undo()
    monkeypatch.setattr(H1K.FR1, "dev_unit", lambda: {"chain": [], "b0": "L"})
    with pytest.raises(C2.NotFrozen, match="цепочка"):
        H1K.gate(p)


def _frame():
    d = pd.bdate_range("2025-06-02", periods=12)
    fr = pd.DataFrame({"date": d, "ticker": "AAA", "y": 1.0})
    fr["tp"] = [*d[1:], pd.Timestamp("2026-01-05")]  # последняя пара закрывается в январе 2026
    fr["i"] = np.arange(len(fr))
    return fr


def _fake_tables(monkeypatch, seen: list):
    def tables(fr, ser):
        seen.append((fr.copy(), {k: np.asarray(v).copy() for k, v in ser.items()}))
        return {"m17": pd.Series({"F": 1.0}), "m17_no2022": pd.Series({"F": 2.0}), "d1": pd.Series({"F": 3.0})}
    monkeypatch.setattr(H1K.FR1, "tables", tables)


def test_sensitivity_subsets_by_tplus_and_aligns_series(monkeypatch):
    fr, seen = _frame(), []
    _fake_tables(monkeypatch, seen)
    ser = {"F": fr["i"].to_numpy(float), "B0": -fr["i"].to_numpy(float)}
    out = H1K.sensitivity(fr, ser)
    sub, ss = seen[0]
    assert out["n"] == len(fr) - 1 == len(sub) and (sub["tp"] <= H1K.FR4.END).all() and np.array_equal(ss["F"], sub["i"].to_numpy(float)) and np.array_equal(ss["B0"], -sub["i"].to_numpy(float))
    assert fr["i"].iloc[-1] not in set(sub["i"]), "строка с t⁺ в январе 2026 попала в подмножество"


def test_sensitivity_mutant_by_date_instead_of_tplus_is_caught(monkeypatch):
    fr, seen = _frame(), []
    _fake_tables(monkeypatch, seen)
    mut = mutant("h1k", ('keep = (fr["tp"] <= FR4.END).to_numpy()', 'keep = (fr["date"] <= FR4.END).to_numpy()'), tag="sens_by_date")

    def drops_last(mod):
        assert mod.sensitivity(fr, {"F": fr["i"].to_numpy(float)})["n"] == len(fr) - 1, "подмножество не по t⁺"
    drops_last(H1K)
    assert caught(drops_last, mut), "чувствительность по дате вместо t⁺ не поймана"


def _old_pickle(tmp_path, keys: pd.DataFrame, ser: dict):
    p = tmp_path / "old.pkl"
    with open(p, "wb") as f:
        pickle.dump({"key": keys[["date", "ticker"]].reset_index(drop=True), "series": ser}, f)
    return p


def test_prev_check_known_answer_and_alignment_by_keys(monkeypatch, tmp_path):
    fr = _frame()
    new = {n: np.zeros(len(fr)) for n in H1K.SAME}
    old_keys = fr.iloc[[11, 3, 0, 5]]  # другой порядок и подмножество ключей
    old = {n: np.zeros(4) for n in H1K.SAME}
    old["F"][1] = 0.25  # ключ i = 3
    monkeypatch.setattr(H1K.H1, "PKL", _old_pickle(tmp_path, old_keys, old))
    out = H1K.prev_check(fr, {**new, "F": np.arange(len(fr)) * 0.0})
    assert out["n_common"] == 4 and out["n_old"] == 4 and np.isclose(out["F"], 0.25) and out["B0"] == 0.0
    shifted = {**new, "F": np.where(np.arange(len(fr)) == 0, 0.5, 0.0)}  # новый F отличается на ключе i = 0
    assert np.isclose(H1K.prev_check(fr, shifted)["F"], 0.5)


def _result(pit: float = 0.0, prev: float = 0.0) -> dict:
    key = _frame()[["date", "ticker", "y", "tp"]]
    ser = {k: np.zeros(len(key)) for k in ("H", "X", "L", "B0", "F", "D1r", "C1k")}
    return dict(key=key, series=ser, pit={"max_abs": pit}, prev={"n_common": 1, "n_old": 1, **{n: prev for n in H1K.SAME}},
                d1=pd.Series({"F": 0.3, "D1r": 0.31, "C1k": 1.0}), c2={"d1_perm": [0.32, 0.33]})


def test_save_writes_new_files_once_and_records_four_ids(monkeypatch, tmp_path):
    rec = []
    monkeypatch.setattr(H1K, "PKL", tmp_path / "r.pkl")
    monkeypatch.setattr(H1K, "PQ", tmp_path / "r.parquet")
    monkeypatch.setattr(H1K.reestr, "record", lambda i, v, h: rec.append((i, round(v, 6), h)))
    H1K.save(_result())
    assert [i for i, _, _ in rec] == REG.k_ids() and rec[3][1] == 0.325 and {h for _, _, h in rec} == {1}
    assert (tmp_path / "r.pkl").exists() and (tmp_path / "r.parquet").exists()
    with pytest.raises(FileExistsError):
        H1K.save(_result())


def test_save_refuses_pit_or_prev_mismatch_and_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(H1K, "PKL", tmp_path / "r.pkl")
    monkeypatch.setattr(H1K, "PQ", tmp_path / "r.parquet")
    monkeypatch.setattr(H1K.reestr, "record", lambda *a, **k: pytest.fail("результат записан в реестр"))
    for bad in (_result(pit=1e-12), _result(prev=1e-6)):
        with pytest.raises(RuntimeError):
            H1K.save(bad)
    assert not (tmp_path / "r.pkl").exists() and not (tmp_path / "r.parquet").exists()
    mut = mutant("h1k", ('    if r["pit"]["max_abs"] != 0.0:\n', "    if False:\n"), tag="save_no_pit")

    def refuses_pit(mod):
        monkeypatch.setattr(mod, "PKL", tmp_path / "m.pkl")
        monkeypatch.setattr(mod, "PQ", tmp_path / "m.parquet")
        monkeypatch.setattr(mod.reestr, "record", lambda *a, **k: None)
        try:
            mod.save(_result(pit=1e-12))
        except RuntimeError:
            return
        raise AssertionError("запись при расхождении PIT")
    refuses_pit(H1K)
    assert caught(refuses_pit, mut), "запись при расхождении PIT не поймана"


def test_compute_refuses_other_number_of_keys(monkeypatch):
    fr = _frame()
    monkeypatch.setattr(H1K, "prepare", lambda scope="full": (fr, [], {}, {}))
    with pytest.raises(C2.SpecMismatch, match="39488"):
        H1K.compute()
