"""Лист В4-H22F: `--dev-equal` (побитно с проверенными рядами), PIT в масштабе (dev-часть полного прогона), мутанты «слой видит будущее», sha замыкания."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22f_world as TW
from models_v2.gl3v.lgbm_h22a import anchors, layers
from models_v2.gl3v.lgbm_h22f import __main__ as cli, closure, devequal, frame, run
from models_v2.gl3v.lgbm_h22f import window as W


@pytest.fixture(scope="module")
def world():
    return TW.shared()


def ref(ref_dir, k="S3"):
    return pd.read_parquet(ref_dir / W.REF_NAMES[k])


def test_dev_equal_zero_and_marker_with_code_sha(world, tmp_path, capsys):
    root, ref_dir = world
    paths = TW.paths_in(tmp_path, ref_dir)
    assert devequal.main(root, paths) == 0
    m = json.loads(paths.marker.read_text(encoding="utf-8"))
    assert m["max_abs_dlnF"] == 0.0 and m["status"] == "OK" and m["code_sha256"] == closure.code_sha()
    assert "max |Δ ln F| = 0.0" in capsys.readouterr().out


def test_full_run_dev_part_equals_dev_run_bitwise_all_stages(world):
    root, ref_dir = world
    Dd, Df = frame.build(root, W.DEV), frame.build(root, W.FULL)
    assert len(Df) > len(Dd) and Df["date"].max() > pd.Timestamp("2025-06-01")
    Sd, Sf = run.stages_of(Dd), run.stages_of(Df)
    for k in W.REF_NAMES:
        assert run.dev_diff(Dd, Sd[k], ref(ref_dir, k), same_keys=True) == (0.0, True)
        assert run.dev_diff(Df, Sf[k], ref(ref_dir, k), same_keys=False) == (0.0, True)  # PIT в масштабе: хвост 2022–2025 не меняет dev-строки


def _future_closed_index(date, tp):
    """Мутант: «закрытые» пары берутся по t⁺ ≤ d + 400 суток (параметры слоя видят будущее)."""
    o = np.argsort(tp, kind="stable")
    return o, np.searchsorted(tp[o], date + np.timedelta64(400, "D"), side="right")


_REAL_ROLL = anchors.roll_anchors


def _plus1_anchors(P, **kw):
    R = _REAL_ROLL(P, **kw)
    R[["am", "ag"]] = R.groupby("ticker", sort=False)[["am", "ag"]].shift(-1)
    return R


def test_mutant_layer_parameter_sees_future_breaks_equality_in_full_run(world, monkeypatch):
    root, ref_dir = world
    with monkeypatch.context() as m:
        m.setattr(layers, "closed_index", _future_closed_index)
        D = frame.build(root, W.FULL)
        mx, eq = run.dev_diff(D, run.stages_of(D)["S3"], ref(ref_dir), same_keys=False)
    assert not eq and mx > 0, "MUTANT-CAUGHT: параметр слоя видит будущее"
    print("MUTANT-CAUGHT: параметр слоя видит будущее (dev-часть полного прогона)")


def test_mutant_anchor_sees_next_day_breaks_equality_in_full_run(world, monkeypatch):
    root, ref_dir = world
    with monkeypatch.context() as m:
        m.setattr(anchors, "roll_anchors", _plus1_anchors)
        D = frame.build(root, W.FULL)
        mx, eq = run.dev_diff(D, run.stages_of(D)["S3"], ref(ref_dir), same_keys=False)
    assert not eq and mx > 0
    print("MUTANT-CAUGHT: признак (якорь) видит день d+1")


@pytest.mark.parametrize("mut", ["future_pairs", "anchor_plus1"])
def test_dev_equal_refuses_and_writes_no_marker_on_mutant(world, tmp_path, monkeypatch, mut, capsys):
    root, ref_dir = world
    paths = TW.paths_in(tmp_path, ref_dir)
    if mut == "future_pairs":
        monkeypatch.setattr(layers, "closed_index", _future_closed_index)
    else:
        monkeypatch.setattr(anchors, "roll_anchors", _plus1_anchors)
    assert devequal.main(root, paths) == 1 and not paths.marker.exists()
    assert "отметка не записана" in capsys.readouterr().out


def test_corrupted_rv_after_d_does_not_change_dev_part_in_full_run(world, tmp_path):
    """Порча RV панели с сессии 2300 (≈2023): прогноз строк с датой раньше прежний побитно (якоря и пары — по d)."""
    root, ref_dir = world
    bad = TW.write_world(tmp_path / "bad", corrupt_from=2300)
    # ряд F3 «по построению» не зависит от порчи (прогнозы от чистого мира) — меняется только цель rv строк с t⁺ в порче
    D0, D1 = frame.build(root, W.FULL), frame.build(bad, W.FULL)
    cut = TW.DATES[2300 - 22]
    a, b = run.stages_of(D0)["S3"], run.stages_of(D1)["S3"]
    early0, early1 = (D0["date"] < cut).to_numpy(), (D1["date"] < cut).to_numpy()
    assert early0.sum() == early1.sum() > 10000 and np.array_equal(a[early0], b[early1])


def test_sha_stable_and_sensitive_to_imported_lgbm_module(tmp_path, monkeypatch):
    assert closure.code_sha() == closure.code_sha() and len(closure.code_sha()) == 64
    fs = closure.files()
    assert any(f.endswith("lgbm_h22a/layers.py") for f in fs) and any(f.endswith("common/evalq.py") for f in fs)
    assert not any("/tests/" in f or f.startswith("tests/") for f in fs)
    for f in fs:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(W.REPO / f, tmp_path / f)
    monkeypatch.setattr(W, "REPO", tmp_path)
    s0 = closure.code_sha()
    target = tmp_path / "models_v2/gl3v/lgbm_h22a/layers.py"
    target.write_text(target.read_text(encoding="utf-8") + "\n# правка\n", encoding="utf-8")
    assert closure.code_sha() != s0, "MUTANT-CAUGHT: sha не видит правку импортируемого модуля lgbm_h22a"
    own = tmp_path / "models_v2/gl3v/lgbm_h22f/run.py"
    s1 = closure.code_sha()
    own.write_text(own.read_text(encoding="utf-8") + "\n# правка\n", encoding="utf-8")
    assert closure.code_sha() != s1


def test_cli_sha_prints_same_value_twice(capsys):
    assert cli.main(["--sha"]) == 0 and cli.main(["--sha"]) == 0
    out = capsys.readouterr().out.split()
    assert out[0] == out[1] == closure.code_sha()
