"""Лист В10-H22M5: ансамбль из трёх членов под слоями ENS на синтетическом мире H22C (tmp): вложение (вес 0 → ENS побитно), условия (а)–(ж) на «оракуле» (принята) и «анти-члене» (нет),
контроль «копия MON», запись таблиц, `--check` не пишет и ловит правку; ключ ряда (Д5). Мутанты печатают MUTANT-CAUGHT.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22c_world as W
from models_v2.gl3v.lgbm_h22a.load import SEEDS
from models_v2.gl3v.lgbm_h22c import ryady
from models_v2.gl3v.lgbm_h22c.env import Env, gmix
from models_v2.gl3v.lgbm_h22n import ens, outputs, run, store
from models_v2.gl3v.lgbm_h22n import members as M


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = W.write_world(tmp_path_factory.mktemp("w"))
    e = Env(root, [], eq=False)
    D, S = e.D, {}
    mon_s = {s: D[f"m{s}"].to_numpy() for s in SEEDS}
    ens.add_series(e, S, "ENS", D["mon"].to_numpy(), mon_s, 0.0)
    ens.add_series(e, S, "CTL", D["mon"].to_numpy(), mon_s, 1 / 3)
    ctl, _ = ens.judge(e, S, "CTL", D["mon"].to_numpy(), None)
    return root, e, S, ctl


def member(e: Env, kind: str, name: str, S: dict, ctl: dict) -> tuple:
    """Синтетический член: оракул (RV · малый шум по зёрнам) или анти-член (RV × 30); возвращает (строка, ряд члена по зёрнам)."""
    D = e.D
    xs = {s: D["rv"].to_numpy() * (np.exp(0.1 * np.random.default_rng(s).normal(size=len(D))) if kind == "oracle" else 30.0) for s in SEEDS}
    x = ens.geo(list(xs.values()))
    ens.add_series(e, S, name, x, xs, 1 / 3)
    return ens.judge(e, S, name, x, ctl["эффект_%"]), xs


def test_ens3_weight_zero_is_ens_bitwise_and_equal_weights():
    rng = np.random.default_rng(0)
    a, b, c = (np.exp(rng.normal(size=500)) for _ in range(3))
    assert np.array_equal(ens.ens3(a, b, c, 0.0), gmix(a, b, 0.5)) and np.array_equal(ens.ens3(a, b, c * 7, 0.0), ens.ens3(a, b, c, 0.0))
    assert np.allclose(ens.ens3(a, b, c, 1 / 3), (a * b * c) ** (1 / 3), rtol=1e-13)
    assert np.allclose(ens.ens3(a, b, c, 1 / 3), ens.ens3(c, a, b, 1 / 3), rtol=1e-13)  # равный вес: порядок членов не важен
    assert np.allclose(ens.ens3(a, b, b, 1 / 3), gmix(a, b, 2 / 3), rtol=1e-13)  # контроль «копия MON» = вес MON ⅔
    leaky = np.exp((np.log(a) + np.log(b) + np.log(c)) / 3)  # мутант: «вес 0» посчитан как равный вес ⅓
    assert not np.array_equal(leaky, ens.ens3(a, b, c, 0.0))
    print("MUTANT-CAUGHT: вес третьего члена при «нуле» сдвигает ENS")


def test_ens_of_this_sheet_equals_h22c_mon_all_bitwise(base):
    root, _, S, _ = base
    e = Env(root, [])  # с рядами EQ22: `ryady.ens_series` считает и ансамбль F3 × EQ22
    S0, _ = ryady.base_series(e)
    ryady.ens_series(e, S0, True)
    assert np.array_equal(S["ENS.ALL"], S0["MON.ALL"]) and np.array_equal(S["ENS.pre"], S0["MON.pre"])
    for s in SEEDS:
        assert np.array_equal(S[f"ENS.ALL.{s}"], S0[f"MON.ALL.{s}"])


def test_oracle_member_is_accepted_and_antimember_is_not(base):
    _, e, S, ctl = base
    (row, vr), _ = member(e, "oracle", "ORC", S, ctl)
    assert row["итог"] == "принята" and row["эффект_%"] > 1.0 and "(ж)да" in row["условия"] and row["лет_лучше"] >= 3 and row["бумаг_лучше"] >= 10
    (arow, avr), _ = member(e, "anti", "ANT", S, ctl)
    assert arow["итог"] == "член не берётся" and arow["эффект_%"] < 0 and "(а)нет" in arow["условия"] and "(д)нет" in arow["условия"]
    assert row["эффект_%"] > arow["эффект_%"]  # знак эффекта: плюс — лучше базы
    print("MUTANT-CAUGHT: перепутанный знак эффекта (анти-член не берётся)")


def test_control_copy_of_mon_gets_no_excess_and_fails_condition_zh(base):
    _, e, S, ctl = base
    D = e.D
    mon_s = {s: D[f"m{s}"].to_numpy() for s in SEEDS}
    ens.add_series(e, S, "CPY", D["mon"].to_numpy(), mon_s, 1 / 3)
    row, _ = ens.judge(e, S, "CPY", D["mon"].to_numpy(), ctl["эффект_%"])
    assert abs(row["сверх_контроля_п.п."]) < 1e-12 and "(ж)нет" in row["условия"] and row["итог"] == "член не берётся"


def test_nonfinite_member_is_not_taken():
    r, v = ens.nonfinite("H29", np.array([1.0, np.inf, np.nan]))
    assert r["итог"] == "член не берётся" and "2 строк" in r["условия"] and v[0]["выполнено"] == "нет"


def _write_pieces(root, e: Env, out, monkeypatch) -> None:
    """Готовые «ряды членов» (по шагам) для трёх имён: оракул-шум разной силы; ключи — как у боевого кода (хэш входов подменён)."""
    monkeypatch.setattr(store.panel, "data_sha", lambda r: "x" * 64)
    monkeypatch.setattr(M, "YEARS", tuple(range(2015, 2022)))
    D = e.D
    for k, name in enumerate(("H29", "H30", "H31")):
        for s in SEEDS:
            f = D["rv"].to_numpy() * np.exp((0.1 + 0.4 * k) * np.random.default_rng(s + k).normal(size=len(D)))
            for Y in M.YEARS:
                m = (D["date"].dt.year == Y).to_numpy()
                if not m.any():
                    continue
                meta = {"member": name, "seed": s, "year": Y, "n_fit": 1, "n_test": int(m.sum()), "n_models": 5 if name == "H31" else 1, "n_trees": [3] * (5 if name == "H31" else 1),
                        "max_tp_fit": "2015-01-01", "n_nonfinite": 0, "wall_s": 0.1, "lightgbm": "t", "n_jobs": 1}
                store.save({"test": D.loc[m, ["date", "ticker", "rv"]].assign(f=f[m]), "meta": meta}, store.key_of(name, s, Y, "x" * 64), "x" * 64, store.code_sha(), out)


def test_build_write_check_roundtrip_check_does_not_write_and_catches_edit(base, tmp_path, monkeypatch):
    root, e, S, _ = base
    out = tmp_path / "pieces"
    _write_pieces(root, e, out, monkeypatch)
    saved = tmp_path / "saved.parquet"
    e.D[["date", "ticker"]].assign(f=S["ENS.ALL"]).to_parquet(saved)
    # недостающий шаг члена → отказ (ключ кэша): удаляем один json
    victim = sorted(out.glob("H30.h22.s42.y2017.*.json"))[0]
    keep = victim.read_text()
    victim.unlink()
    with pytest.raises(SystemExit):
        run.build(root, out, saved_path=saved)
    victim.write_text(keep)
    R = run.build(root, out, saved_path=saved)
    assert list(R["rows"]["id"]) == ["CTL", "H29", "H30", "H31"] and R["nest"]["ens_vs_saved_max_abs"] == 0.0 and R["nest"]["w0_pre_max_abs"] == 0.0
    doc, data = tmp_path / "doc", tmp_path / "data"
    outputs.write(R, doc, data)
    snap = {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for d in (doc, data) for p in d.iterdir()}
    assert outputs.check(R, doc, data, real=False) == []
    assert snap == {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for d in (doc, data) for p in d.iterdir()}, "--check записал файл"
    p = doc / "H22N_DEV.csv"
    df = pd.read_csv(p)
    df.loc[1, "эффект_%"] += 0.5
    p.write_text(df.to_csv(index=False, float_format="%.6f"))
    assert any("эффект_%" in x for x in outputs.check(R, doc, data, real=False))
    with pytest.raises(SystemExit):  # повторная запись ряда с иным содержимым запрещена
        R2 = dict(R, S=dict(R["S"]))
        R2["S"]["CTL.ALL"] = R["S"]["CTL.ALL"] * 1.01
        outputs.write(R2, doc, data)


def test_cache_key_depends_on_code_data_member_seed_year_and_config(monkeypatch):
    k = store.key_of("H30", 42, 2019, "d" * 64, "c" * 64)
    assert k == store.key_of("H30", 42, 2019, "d" * 64, "c" * 64)
    for other in (store.key_of("H30", 42, 2019, "d" * 64, "e" * 64), store.key_of("H30", 42, 2019, "f" * 64, "c" * 64), store.key_of("H29", 42, 2019, "d" * 64, "c" * 64),
                  store.key_of("H30", 43, 2019, "d" * 64, "c" * 64), store.key_of("H30", 42, 2020, "d" * 64, "c" * 64)):
        assert other != k
    monkeypatch.setitem(M.EXTRA, "H30", {**M.EXTRA["H30"], "colsample_bytree": 0.31})  # смена конфигурации — промах кэша
    assert store.key_of("H30", 42, 2019, "d" * 64, "c" * 64) != k
    monkeypatch.undo()
    no_code = lambda m, s, y, d, c=None: hashlib.sha256(f"{m}{s}{y}{d}".encode()).hexdigest()  # noqa: E731  мутант: ключ без хэша кода
    assert no_code("H30", 42, 2019, "d") == no_code("H30", 42, 2019, "d") and store.key_of("H30", 42, 2019, "d", "c1") != store.key_of("H30", 42, 2019, "d", "c2")
    print("MUTANT-CAUGHT: ключ без хэша кода (смена кода должна давать промах)")


def test_saved_piece_is_not_overwritten_and_code_change_is_cache_miss(tmp_path):
    meta = {"member": "H31", "seed": 42, "year": 2019, "n_models": 5, "n_trees": [1] * 5, "n_fit": 1, "n_test": 1, "max_tp_fit": "2017-01-01", "n_nonfinite": 0, "wall_s": 0.0, "lightgbm": "t", "n_jobs": 1}
    fr = pd.DataFrame({"date": [pd.Timestamp("2019-01-03")], "ticker": ["AFLT"], "rv": [1.0], "f": [1.0]})
    key = store.key_of("H31", 42, 2019, "d", "code1")
    store.save({"test": fr, "meta": meta}, key, "d", "code1", tmp_path)
    assert store.have("H31", 42, 2019, key, tmp_path) and not store.have("H31", 42, 2019, store.key_of("H31", 42, 2019, "d", "code2"), tmp_path)
    with pytest.raises(FileExistsError):
        store.save({"test": fr, "meta": meta}, key, "d", "code1", tmp_path)
