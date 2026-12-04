"""Лист В6-H22G: `--dev-equal` (побитно с рядами `lgbm_h22a` / `lgbm_h22c`), PIT в масштабе (dev-часть полного прогона), мутанты «слой / признак / режим видит будущее», sha замыкания."""
from __future__ import annotations

import dataclasses
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22g_world as TW
from models_v2.gl3v.lgbm_h22a import anchors, layers
from models_v2.gl3v.lgbm_h22c import market
from models_v2.gl3v.lgbm_h22g import __main__ as cli, closure, devequal, frame, run
from models_v2.gl3v.lgbm_h22g import window as W

NAMES = tuple(W.CANDS)


@pytest.fixture(scope="module")
def world():
    return TW.shared()


@pytest.fixture(autouse=True)
def _pin_mon_sha(monkeypatch):
    """На синтетике записанные в `window.py` sha файлов MON заменяются sha файлов мира (проверка sha — отдельный тест)."""
    monkeypatch.setattr(W, "MON_FULL_SHA", TW.sha_pins(TW.shared()[0]))


def both(world, name):
    """(ряды dev-прогона, ряды full-прогона, кадры) кандидата."""
    root, _ = world
    ed, ef = frame.build(root, W.DEV, W.CANDS[name]), frame.build(root, W.FULL, W.CANDS[name])
    return run.series_of(W.CANDS[name], ed), run.series_of(W.CANDS[name], ef), ed.D, ef.D


@pytest.mark.parametrize("name", NAMES)
def test_dev_equal_zero_marker_with_code_sha_and_m17(world, tmp_path, capsys, name):
    root, ref = world
    paths = TW.paths_in(tmp_path, ref, name)
    assert devequal.main(root, paths) == 0
    m = json.loads(paths.marker.read_text(encoding="utf-8"))
    assert m["max_abs_dlnF"] == 0.0 and m["status"] == "OK" and m["code_sha256"] == closure.code_sha() and m["candidate"] == name
    assert "max |Δ ln F| = 0.0" in capsys.readouterr().out


@pytest.mark.parametrize("name", NAMES)
def test_dev_equal_refuses_when_m17_dev_differs_from_report(world, tmp_path, name):
    root, ref = world
    paths = TW.paths_in(tmp_path, ref, name)
    paths = dataclasses.replace(paths, cand=dataclasses.replace(paths.cand, m17_dev=paths.cand.m17_dev + 1e-4))
    assert devequal.main(root, paths) == 1 and not paths.marker.exists()


@pytest.mark.parametrize("name", NAMES)
def test_layers_are_not_trivial_on_synthetic_world(world, name):
    """Известный ответ мира: слои действуют (потолок и календарь меняют ряд), иначе побитное равенство ничего не проверяет."""
    Sd, _, Dd, _ = both(world, name)
    f = Sd[W.CANDS[name].final]
    base = Sd["S3"] if name == "H22-10.S4" else Sd["ENS.S3"]
    assert (f != base).mean() > 0.01 and np.isfinite(f).all()


@pytest.mark.parametrize("name", NAMES)
def test_full_run_dev_part_equals_dev_run_bitwise_all_stages(world, name):
    root, ref = world
    Sd, Sf, Dd, Df = both(world, name)
    paths = TW.paths_in(world[0], ref, name)  # только чтение
    assert len(Df) > len(Dd) and Df["date"].max() > pd.Timestamp("2025-06-01")
    rd, _ = run.compare_refs(paths, Dd, Sd, same_keys=True)
    rf, _ = run.compare_refs(paths, Df, Sf, same_keys=False)  # PIT в масштабе: хвост 2022–2025 не меняет dev-строки
    assert all(eq and mx == 0.0 for _, _, mx, eq in rd + rf) and len(rd) == len(W.CANDS[name].refs)


def _future_closed_index(date, tp):
    """Мутант: «закрытые» пары берутся по t⁺ ≤ d + 400 суток (параметры слоя видят будущее)."""
    o = np.argsort(tp, kind="stable")
    return o, np.searchsorted(tp[o], date + np.timedelta64(400, "D"), side="right")


_REAL_ROLL = anchors.roll_anchors


def _plus1_anchors(P, **kw):
    R = _REAL_ROLL(P, **kw)
    R[["am", "ag"]] = R.groupby("ticker", sort=False)[["am", "ag"]].shift(-1)
    return R


def _next_day_regime(X, k=market.K, mem=market.MEM, shift=0):
    """Мутант: режим всплеска дня d считается по рыночной RV дня d + 1."""
    lk = float(np.log(k))
    c = lambda col: X[col].shift(-1)  # noqa: E731
    return ((c(f"mx{mem}") - c("L504")) > lk) & ((c("s5") - c("L504")) <= lk)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("mut", ["future_pairs", "anchor_plus1", "regime_next_day"])
def test_mutants_break_dev_part_equality_in_full_run(world, monkeypatch, name, mut):
    root, ref = world
    paths = TW.paths_in(world[0], ref, name)
    with monkeypatch.context() as m:
        if mut == "future_pairs":
            m.setattr(layers, "closed_index", _future_closed_index)
        elif mut == "anchor_plus1":
            m.setattr(anchors, "roll_anchors", _plus1_anchors)
        else:
            m.setattr(market, "fade_mask", _next_day_regime)
        e = frame.build(root, W.FULL, W.CANDS[name])
        rows, _ = run.compare_refs(paths, e.D, run.series_of(W.CANDS[name], e), same_keys=False)
    assert not all(eq for *_, eq in rows), f"mutant {mut} not caught"
    print(f"MUTANT-CAUGHT: {mut} ({name})")


@pytest.mark.parametrize("mut", ["future_pairs", "anchor_plus1", "regime_next_day"])
def test_dev_equal_refuses_and_writes_no_marker_on_mutant(world, tmp_path, monkeypatch, mut):
    root, ref = world
    paths = TW.paths_in(tmp_path, ref, "H22-11.ENS")
    target = {"future_pairs": (layers, "closed_index", _future_closed_index), "anchor_plus1": (anchors, "roll_anchors", _plus1_anchors),
              "regime_next_day": (market, "fade_mask", _next_day_regime)}[mut]
    monkeypatch.setattr(*target)
    assert devequal.main(root, paths) == 1 and not paths.marker.exists()


def test_corrupted_rv_after_d_does_not_change_earlier_rows_in_full_run(world, tmp_path, monkeypatch):
    """Порча RV панели с сессии 2300 (≈2023): ряд кандидата в строках с датой раньше (с запасом в 22 сессии) прежний побитно — параметры PIT и режим только по d."""
    root, _ = world
    bad = TW.write_world(tmp_path / "bad", corrupt_from=2300)
    cut = TW.DATES[2300 - 22]
    for name in NAMES:
        c = W.CANDS[name]
        e0 = frame.build(root, W.FULL, c)
        monkeypatch.setattr(W, "MON_FULL_SHA", TW.sha_pins(bad))
        e1 = frame.build(bad, W.FULL, c)
        monkeypatch.setattr(W, "MON_FULL_SHA", TW.sha_pins(root))
        a, b = run.series_of(c, e0)[c.final], run.series_of(c, e1)[c.final]
        m0, m1 = (e0.D["date"] < cut).to_numpy(), (e1.D["date"] < cut).to_numpy()
        assert m0.sum() == m1.sum() > 10000 and np.array_equal(a[m0], b[m1])


def test_ensemble_of_f3_with_itself_equals_s4_up_to_rounding(world, tmp_path, monkeypatch):
    """Известный ответ: если MON ≡ F3, ансамбль ½ ln F3 + ½ ln MON = F3, и H22-11.ENS совпадает с H22-10.S4 (до округления exp∘ln)."""
    root, _ = world
    twin = tmp_path / "twin"
    shutil.copytree(root, twin)
    F3 = pd.read_parquet(root / W.FULL.series_rel)
    for s in W.SEEDS:
        F3.to_parquet(twin / W.mon_rel(W.FULL, s), index=False)
    monkeypatch.setattr(W, "MON_FULL_SHA", TW.sha_pins(twin))
    ens, s4 = frame.build(twin, W.FULL, W.CANDS["H22-11.ENS"]), frame.build(twin, W.FULL, W.CANDS["H22-10.S4"])
    a, b = run.series_of(W.CANDS["H22-11.ENS"], ens)["ENS"], run.series_of(W.CANDS["H22-10.S4"], s4)["S4"]
    assert np.allclose(a, b, rtol=1e-9) and not np.array_equal(a, ens.D["f3"].to_numpy())


def test_sha_stable_and_sensitive_to_imported_modules(tmp_path, monkeypatch):
    assert closure.code_sha() == closure.code_sha() and len(closure.code_sha()) == 64
    fs = closure.files()
    for part in ("lgbm_h22a/layers.py", "lgbm_h22c/sloi.py", "lgbm_h22c/cal.py", "lgbm_h22f/run.py", "lgbm_h22g/gate.py", "common/evalq.py"):
        assert any(f.endswith(part) for f in fs), part
    assert not any("/tests/" in f or f.startswith("tests/") for f in fs)
    for f in fs:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(W.REPO / f, tmp_path / f)
    monkeypatch.setattr(W, "REPO", tmp_path)
    for rel in ("models_v2/gl3v/lgbm_h22c/sloi.py", "models_v2/gl3v/lgbm_h22g/run.py"):
        s0, target = closure.code_sha(), tmp_path / rel
        target.write_text(target.read_text(encoding="utf-8") + "\n# правка\n", encoding="utf-8")
        assert closure.code_sha() != s0, f"MUTANT-CAUGHT: sha не видит правку {rel}"
    print("MUTANT-CAUGHT: sha замыкания видит правку импортируемого lgbm_h22c и своего модуля")


def test_cli_sha_prints_same_value_twice(capsys):
    assert cli.main(["--sha"]) == 0 and cli.main(["--sha", "--cand", "H22-10.S4"]) == 0
    out = capsys.readouterr().out.split()
    assert out[0] == out[1] == closure.code_sha()
