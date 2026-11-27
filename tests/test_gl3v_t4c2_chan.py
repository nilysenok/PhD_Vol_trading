"""Р3-T4P: каналы цикла 2 — калиброванные ряды KAL (толкование (30)): манифест, основная спецификация, метка калибровки, зёрна.

Мутации (копии в scratchpad): канал без калибровки при включённой калибровке; вариант не равен выбранному на dev;
повторная калибровка поверх калиброванного канала (метка снята); канал = зерно 42 вместо геометрического среднего зёрен.
Реальные ряды только читаются (dev 2017–2021).
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq
from models_v2.gl3v.kal import spec as kspec
from tests.gl3v_t4c2_helpers import caught, mutant, real

C = real("chan")
PROV = {"H": C.Chan("H", "HARC", "KL1", 5), "X": C.Chan("X", "XGBU", "KL1", 5), "L": C.Chan("L", "LGB", "KL4", 5)}
D1_DEV = {"HARC": 0.370678, "XGBU": 0.380064, "LGB": 0.403716}  # KAL_OSN.csv, D1_dev основной спецификации (среднее D1 по зёрнам)
YEARS = tuple(range(2017, 2022))


def _sel(tmp_path, model, variant):
    p = tmp_path / "sel.csv"
    pd.DataFrame([{"model": model, "h": 5, "selected": variant}]).to_csv(p, index=False)
    return p


def test_no_manifest_refuses_not_frozen(tmp_path):
    with pytest.raises(C.NotFrozen):
        C.load_manifest(5, tmp_path / "CHANNELS_h5.json")


def _write_manifest(p, chans, bad_sha=False):
    e = {r: {"model": c.model, "variant": c.variant, "sha256": ("0" * 64 if bad_sha else C.sha_file(c.path))} for r, c in chans.items()}
    p.write_text(json.dumps({"h": 5, "channels": e}), encoding="utf-8")


def test_manifest_roundtrip_and_sha_mismatch_refuses(tmp_path):
    p = tmp_path / "m.json"
    _write_manifest(p, PROV)
    assert {r: (c.model, c.variant) for r, c in C.load_manifest(5, p).items()} == {r: (c.model, c.variant) for r, c in PROV.items()}
    _write_manifest(p, PROV, bad_sha=True)
    with pytest.raises(C.NotFrozen):
        C.load_manifest(5, p)


def _refuses(exc, fn):
    """Проверка отказа, пригодная для мутантов: падает AssertionError (не pytest.Failed), если отказа нет."""
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"нет отказа {exc.__name__}")


def _spec_checks():
    for ch in PROV.values():
        C.check_spec(ch)
    _refuses(C.SpecMismatch, lambda: C.check_spec(C.Chan("H", "HARC", "KL0", 5)))  # некалиброванный канал


def _kl0_when_calibration_on(M, tmp_path):
    """Даже если выбор dev «КЛ0» записан как выбранный, у ячейки с допустимыми вариантами канал без калибровки отказывает."""
    _refuses(M.SpecMismatch, lambda: M.check_spec(M.Chan("H", "HARC", "KL0", 5), _sel(tmp_path, "HARC", "KL0")))


def _variant_not_selected(M):
    """Вариант КЛ4 допустим для HAR-C, но на dev выбран КЛ1."""
    _refuses(M.SpecMismatch, lambda: M.check_spec(M.Chan("H", "HARC", "KL4", 5)))


def test_spec_variant_must_equal_selected_and_not_kl0(tmp_path):
    _spec_checks()
    _kl0_when_calibration_on(C, tmp_path)
    _variant_not_selected(C)


def test_mutation_uncalibrated_channel_accepted_is_caught(tmp_path):
    m = mutant("chan", ('if ch.variant == "KL0" and c.variants and not c.included:', 'if False:'), tag="kl0_accepted")
    assert caught(_kl0_when_calibration_on, m, tmp_path), "канал без калибровки при включённой калибровке не отвергнут"
    m2 = mutant("chan", ("if ch.variant != want:", "if False:"), tag="variant_not_selected")
    assert caught(_variant_not_selected, m2), "вариант ≠ выбранному на dev не отвергнут"


@pytest.fixture(scope="module")
def real_frame():
    return C.frame(PROV)


def test_real_frame_keys_scope_seeds_and_known_levels(real_frame):
    fr = real_frame
    assert len(fr) == 21386 and fr["tp"].max() <= pd.Timestamp("2021-12-31") and (fr["y"] > 0).all()
    assert fr.attrs["n_seeds"] == {"H": 1, "X": 3, "L": 3}
    assert not fr.duplicated(["date", "ticker"]).any() and fr["ticker"].nunique() == 17
    L = evalq.align({"h": pd.DataFrame({"date": fr["date"], "ticker": fr["ticker"], "rv": fr["y"], "f": np.exp(fr["lh"])})})
    assert abs(float(evalq.d1(L, ["h"], YEARS)["h"]) - D1_DEV["HARC"]) < 1e-6, "канал H не воспроизводит D1_dev KAL_OSN"


def test_read_channel_reproduces_kal_per_seed_levels():
    for r in ("X", "L"):
        ch = PROV[r]
        d = pd.read_parquet(ch.path)
        cols = sorted(c for c in d.columns if c.startswith("f_s"))
        v = [float(evalq.d1(evalq.align({"s": d[["date", "ticker", "rv"]].assign(f=d[c])}), ["s"], YEARS)["s"]) for c in cols]
        assert len(cols) == 3 and abs(np.mean(v) - D1_DEV[ch.model]) < 1e-6


def _geo_of_three(M, fr_):
    ch = PROV["X"]
    d = pd.read_parquet(ch.path).sort_values(["date", "ticker"]).reset_index(drop=True)
    want = np.log(d[["f_s0", "f_s1", "f_s2"]].to_numpy(float)).mean(axis=1)
    got = M.read_channel(ch)["lf"].to_numpy(float)
    assert np.allclose(got, want, atol=1e-14) and not np.allclose(got, np.log(d["f_s0"].to_numpy(float))), "канал не среднее трёх зёрен"


def test_channel_is_geometric_mean_of_three_seeds_mutation_seed42_caught(real_frame):
    _geo_of_three(C, real_frame)
    m = mutant("chan", ("lf=ln.mean(axis=1)", "lf=ln[:, 0]"), tag="seed42_only")
    assert caught(_geo_of_three, m, real_frame), "канал = зерно 42 не поймано"


def _recal_refused(M):
    _refuses(kspec.AlreadyCalibrated, lambda: M.recalibrate(M.read_channel(PROV["H"]), "KL1", kspec.cell("HARC", 5)))


def test_recalibration_over_calibrated_channel_refused_mutation_caught():
    _recal_refused(C)
    m = mutant("chan", ('    out.attrs["kal"] = ch.variant\n', "    out.attrs = {}\n"), tag="label_dropped")
    assert caught(_recal_refused, m), "повторная калибровка поверх калиброванного канала не отвергнута"


def test_read_channel_refuses_wrong_or_missing_label(tmp_path, monkeypatch):
    src, name = PROV["H"].path, PROV["H"].path.name
    d = pd.read_parquet(src)
    d.attrs = {}
    d.to_parquet(tmp_path / name)
    monkeypatch.setattr(C.kspec, "KAL_DATA", tmp_path)
    with pytest.raises(C.SpecMismatch):
        C.read_channel(PROV["H"])


def test_frame_refuses_fact_mismatch(tmp_path, monkeypatch):
    for ch in PROV.values():
        shutil.copy(ch.path, tmp_path / ch.path.name)
    x = tmp_path / PROV["X"].path.name
    d = pd.read_parquet(x)
    attrs = dict(d.attrs)
    d["rv"] = d["rv"] * 1.01
    d.attrs = attrs
    d.to_parquet(x)
    monkeypatch.setattr(C.kspec, "KAL_DATA", tmp_path)
    with pytest.raises(C.SpecMismatch):
        C.frame(PROV)
