"""Тесты листа В22-CHLEN (третий член на устойчивой базе BAG). Синтетика, настоящих данных не читают, в сеть не ходят.
Мутанты — подмена: инвариант обязан упасть (`MUTANT-CAUGHT`): арифметическое среднее вместо среднего ln; сдвиг контроля через границу бумаг; кандидат, выровненный по t⁺ вместо d; строка после 31.12.2021;
нестрогие пороги правил; контроль, равный кандидату.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22e import __main__ as CLI, cand as CD, define as DE, outputs as O, score as MS
from models_v2.gl3v.lgbm_h22n import ens


def frame(n: int = 6, tick=("A", "B")) -> pd.DataFrame:
    d = pd.bdate_range("2020-01-01", periods=n)
    rows = [{"date": x, "ticker": t, "tp": d[min(i + 2, n - 1)], "rv": 0.01 * (1 + i) * (1 + k)} for k, t in enumerate(tick) for i, x in enumerate(d)]
    return pd.DataFrame(rows)


def test_mean3_known_answer_and_equals_ens3():
    f3, mon, x = np.exp([0.0, 1.0]), np.exp([3.0, 1.0]), np.exp([6.0, 1.0])
    got = DE.mean3(f3, mon, x)
    assert np.allclose(np.log(got), [3.0, 1.0], rtol=0, atol=1e-12)  # (0 + 3 + 6)/3 = 3; (1 + 1 + 1)/3 = 1
    assert np.allclose(got, ens.ens3(f3, mon, x, 1 / 3), rtol=1e-12, atol=0)
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: арифметическое среднее F вместо среднего ln F
        assert np.allclose((f3 + mon + x) / 3, got, rtol=1e-9, atol=0)


def test_copy_mon_has_mon_weight_two_thirds():
    f3, mon = np.exp([0.0, 2.0]), np.exp([3.0, 5.0])
    got = DE.copy_mon(f3, mon)
    assert np.allclose(np.log(got), [(0 + 2 * 3) / 3, (2 + 2 * 5) / 3], rtol=0, atol=1e-12)
    assert np.allclose(got, ens.ens3(f3, mon, mon, 1 / 3), rtol=1e-12, atol=0)
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: вес F3 ⅔ вместо вес MON ⅔
        assert np.allclose(np.log(DE.mean3(f3, f3, mon)), np.log(got), rtol=0, atol=1e-9)


def test_shift_cyclic_per_ticker_known_answer():
    D = frame(6)
    x = np.arange(12, dtype=float) + 1.0  # A: 1…6, B: 7…12
    out = DE.shift_cyclic(x, D["ticker"].to_numpy(), D["date"].to_numpy(), k=2)
    assert out.tolist() == [5, 6, 1, 2, 3, 4, 11, 12, 7, 8, 9, 10]  # значение строки i := строки i − 2 по кругу внутри бумаги
    assert np.array_equal(np.sort(out), np.sort(x)) and not np.array_equal(out, x)
    perm = np.random.default_rng(1).permutation(len(D))  # порядок строк в кадре не важен: сдвиг по возрастанию даты
    out2 = DE.shift_cyclic(x[perm], D["ticker"].to_numpy()[perm], D["date"].to_numpy()[perm], k=2)
    assert np.array_equal(out2, out[perm])
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: сдвиг по всему кадру тянет значения через границу бумаг
        assert np.array_equal(np.roll(x, 2), out)
    with pytest.raises(ValueError):
        DE.shift_cyclic(x[:6], D["ticker"].to_numpy()[:6], D["date"].to_numpy()[:6], k=6)


def test_check_cut_refuses_after_2021():
    D = frame(4)
    D["date"], D["tp"] = pd.bdate_range("2021-12-20", periods=4).tolist() * 2, pd.bdate_range("2021-12-22", periods=4).tolist() * 2
    DE.check_cut(D)
    bad = D.copy()
    bad.loc[0, "tp"] = pd.Timestamp("2022-01-03")
    with pytest.raises(ValueError):
        DE.check_cut(bad)  # t⁺ позже 31.12.2021
    bad = D.copy()
    bad.loc[0, "date"] = pd.Timestamp("2022-01-03")
    with pytest.raises(ValueError):
        DE.check_cut(bad)
    with pytest.raises(ValueError):
        DE.check_cut(D.iloc[0:0])
    assert DE.check_cut.__defaults__[0] == pd.Timestamp("2021-12-31")


def test_coverage_counts_and_refusal():
    D = frame(4)
    fr = D[["date", "ticker", "rv"]].assign(f=1.0).iloc[1:].reset_index(drop=True)  # без первой строки
    extra = pd.DataFrame({"date": [pd.Timestamp("2030-01-01")], "ticker": ["A"], "rv": [1.0], "f": [1.0]})
    c = CD.coverage(D, pd.concat([fr, extra, fr.iloc[[0]]], ignore_index=True))
    assert (c["кадр_без_ряда"], c["ряд_вне_кадра"], c["дубли_ключей"], c["нечисловой_прогноз"]) == (1, 1, 1, 0)
    with pytest.raises(SystemExit):
        CD.aligned(D, {42: fr, 43: fr, 44: fr})  # покрытие неполное — отказ, молча не заполняется
    nan = D[["date", "ticker", "rv"]].assign(f=1.0)
    nan.loc[2, "f"] = np.nan
    assert CD.coverage(D, nan)["нечисловой_прогноз"] == 1


def test_aligned_known_answer_and_mutant_aligned_by_tp_is_caught():
    D = frame(6)
    fr = D[["date", "ticker", "rv"]].assign(f=np.exp(np.arange(len(D)) / 10.0))
    x, xs = CD.aligned(D, {42: fr, 43: fr, 44: fr})
    assert np.allclose(x, fr["f"].to_numpy(), rtol=1e-12, atol=0) and set(xs) == {42, 43, 44}
    mut = fr.assign(date=D["tp"].to_numpy())  # MUTANT: кандидат выровнен по t⁺ вместо d
    with pytest.raises(SystemExit):
        CD.aligned(D, {42: mut, 43: mut, 44: mut})
    shifted = fr.assign(rv=np.roll(fr["rv"].to_numpy(), 1))  # те же ключи, факт RV со сдвигом
    with pytest.raises(SystemExit):
        CD.aligned(D, {42: shifted, 43: shifted, 44: shifted})


def test_aligned_refuses_duplicates_and_nonfinite():
    D = frame(5)
    fr = D[["date", "ticker", "rv"]].assign(f=1.5)
    dup = pd.concat([fr, fr.iloc[[3]]], ignore_index=True)
    with pytest.raises(SystemExit):
        CD.aligned(D, {42: dup, 43: fr, 44: fr})  # дубль ключа: молча не усредняется и не отбрасывается
    nan = fr.copy()
    nan.loc[4, "f"] = np.nan
    with pytest.raises(SystemExit):
        CD.aligned(D, {42: fr, 43: nan, 44: fr})  # нечисловой прогноз не заполняется


def fake_env():
    return SimpleNamespace(s3=lambda x: x, layers4=lambda x, cal: x)  # слои-тождество: проверяется сборка версии, не слои


def test_add_candidate_builds_version_control_and_solo():
    D = frame(8)
    n = len(D)
    f3, mon, x = (np.exp(np.random.default_rng(i).normal(size=n)) for i in (1, 2, 3))
    f3s, mons, xs = ({s: np.exp(np.random.default_rng(10 * i + s).normal(size=n)) for s in DE.SEEDS} for i in (1, 2, 3))
    with pytest.raises(ValueError):  # на кадре короче 252 сессий контроль невозможен — отказ, не молчаливый сдвиг
        MS.add_candidate(fake_env(), {}, "H22-93", f3, mon, f3s, mons, x, xs, D)
    D = frame(DE.SHIFT + 5)
    n = len(D)
    f3, mon, x = (np.exp(np.random.default_rng(i).normal(size=n)) for i in (1, 2, 3))
    f3s, mons, xs = ({s: np.exp(np.random.default_rng(10 * i + s).normal(size=n)) for s in DE.SEEDS} for i in (1, 2, 3))
    S: dict = {}
    MS.add_candidate(fake_env(), S, "H22-93", f3, mon, f3s, mons, x, xs, D)
    assert np.allclose(S["BAG3.T.ALL"], DE.mean3(f3, mon, x), rtol=1e-12, atol=0) and np.array_equal(S["BAG3.T.SOLO"], x)
    assert all(np.allclose(S[f"BAG3.T.ALL.{s}"], DE.mean3(f3s[s], mons[s], xs[s]), rtol=1e-12, atol=0) for s in DE.SEEDS)


def test_add_candidate_control_differs_from_candidate_on_long_frame():
    D = frame(DE.SHIFT + 20)
    n = len(D)
    g = np.random.default_rng(5)
    f3, mon, x = (np.exp(g.normal(size=n)) for _ in range(3))
    seeds = {s: f3 for s in DE.SEEDS}
    S: dict = {}
    MS.add_candidate(fake_env(), S, "H22-94", f3, mon, seeds, seeds, x, seeds, D)
    assert not np.allclose(S["BAG3.H.CTL"], S["BAG3.H.ALL"]) and np.array_equal(np.sort(np.log(S["BAG3.H.CTL"])), np.sort(np.log(DE.mean3(f3, mon, DE.shift_cyclic(x, D["ticker"].to_numpy(), D["date"].to_numpy())))))
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: контроль равен кандидату (сдвиг 0)
        mut = DE.mean3(f3, mon, DE.shift_cyclic(x, D["ticker"].to_numpy(), D["date"].to_numpy(), k=0))
        assert not np.allclose(mut, S["BAG3.H.ALL"])


R2_OK = {"а": True, "б": True, "в": True, "г": True, "д": True}


def test_accept1_requires_every_condition_and_is_strict():
    ok = DE.accept1(R2_OK, 0.5, 0.4, 2.0, 1.0)
    assert ok["прошёл"] is True
    for k in R2_OK:  # любое условие R2 ложно — не прошёл
        assert DE.accept1({**R2_OK, k: False}, 0.5, 0.4, 2.0, 1.0)["прошёл"] is False
    assert DE.accept1({**R2_OK, "д": None}, 0.5, 0.4, 2.0, 1.0)["прошёл"] is False  # н/п не засчитывается
    assert DE.accept1(R2_OK, 0.0, 0.4, 2.0, 1.0)["прошёл"] is False  # плюс без 2020 года строго > 0
    assert DE.accept1(R2_OK, 0.5, 1.0, 2.0, 1.0)["прошёл"] is False  # контроль ровно ½ эффекта — не меньше
    assert DE.accept1(R2_OK, 0.5, -3.0, 2.0, 2.0)["прошёл"] is False  # эффект не больше копии MON (равен)
    assert DE.accept1(R2_OK, 0.5, 0.0, -1.0, -2.0)["прошёл"] is False  # эффект ≤ 0: контроль «меньше половины» не засчитывается
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: нестрогое сравнение с копией MON пропустило бы равенство
        assert DE.accept1(R2_OK, 0.5, -3.0, 2.0, 2.0)["прошёл"] is not False


def test_accept2_both_readings_of_spread():
    assert DE.accept2(R2_OK, 0.02, 0.03, 0.1)["принято"] is True
    assert DE.accept2(R2_OK, 0.034, 0.05, 0.1)["принято"] is False  # меньше BAG8, но не меньше 0,0315
    assert DE.accept2(R2_OK, 0.02, 0.01, 0.1)["принято"] is False  # меньше 0,0315, но не меньше BAG8
    assert DE.accept2(R2_OK, 0.02, 0.03, -0.1)["принято"] is False
    assert DE.spread([0.45, 0.48, 0.46]) == pytest.approx(0.03)


def test_manifest_sha_and_missing_and_forbidden(tmp_path, monkeypatch):
    paths = []
    for i, (s, Y) in enumerate((s, Y) for s in DE.SEEDS for Y in DE.YEARS):
        p = tmp_path / f"X.h22.s{s}.y{Y}.abc.parquet"
        p.write_bytes(f"data{i}".encode())
        paths.append((s, Y, p))
    monkeypatch.setattr(CD, "step_paths", lambda series, root: paths)
    m = CD.manifest("X", "R")
    assert len(m) == 16 and m.iloc[0]["sha256"] == hashlib.sha256(b"data0").hexdigest()
    assert m.iloc[-1]["sha256"] == hashlib.sha256("".join(m.iloc[:-1]["sha256"]).encode()).hexdigest()
    paths[3][2].unlink()
    with pytest.raises(SystemExit):
        CD.manifest("X", "R")
    bad = tmp_path / "X.full.s42.parquet"
    bad.write_bytes(b"x")
    paths[3] = (paths[3][0], paths[3][1], bad)
    with pytest.raises(ValueError):
        CD.manifest("X", "R")


def test_cli_refuses_gate_full_and_unknown():
    for a in (["--gate"], ["--full", "--base"], ["--zzz"], ["--base"], ["--base", "--table", "--data-root", "R"]):
        mode, msg = CLI.parse(a)
        assert mode is None and msg
    assert CLI.parse(["--data-root", "R", "--table"]) == ("--table", "R") and CLI.parse(["--check-cards"]) == ("--check-cards", None)
    assert CLI.main(["--gate"]) == 2


def test_cards_bad_detects_wrong_sha(tmp_path, monkeypatch):
    (tmp_path / "REGISTR.md").write_text("REGISTERED_AT: 2026-12-05 17:10:00 MSK\n\n| id | файл | sha256 | время |\n| H22-93 | `docs/plany/lgbm/gipotezy_h22_r16/H22-93.md` | " + "0" * 64 + " | x |\n")
    monkeypatch.setattr(O, "DOC", tmp_path)
    assert any("sha не совпал" in b for b in CLI.cards_bad())


def test_known_answers_and_tags_are_declared():
    assert MS.KNOWN == {"ENS.K": 0.434424, "BAG": 0.459742, "BAG.b1-8": 0.459145, "MON.only": 0.426707}
    assert set(MS.TAG) == set(CD.CANDS) == {"H22-93", "H22-94", "H22-95"} and DE.SHIFT == 252
    assert [v[0] for v in CD.CANDS.values()] == ["H40", "Fa", "S0-1"]
