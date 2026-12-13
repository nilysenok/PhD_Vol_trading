"""S-T-DATA, готовые выходы и `--check`: тождество на 3124 сессиях, C0 из таблицы, проверки только читают (мутация T-M11; класс № 123, 145).
Тест не пишет в data/ и docs/: проверки идут на копиях выходов во tmp, исходники сверяются по sha256 до и после."""
import hashlib
import shutil

import numpy as np
import pandas as pd
import pytest

import test_s18_t_data_h as H
from models_v2.s18 import cm_feat as CMF

T, CHK = H.T, H.CHK
SRC = [T.LABELS, T.FEAT, CHK.C0_CSV, CHK.DATA_MD, CHK.CKPT]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in SRC), reason="выходы T-DATA не записаны")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_real_labels_identity_equal_c_sessions_bitwise_and_s0():
    lab, tab = pd.read_parquet(T.LABELS), CMF.load_c()
    assert len(lab) == 3124 and (lab.index == tab.index).all()
    for k, kc in (("c", "rv_common"), ("p", "rv_specific"), ("u", "rv_uncovered")):
        assert np.array_equal(lab[k].to_numpy(), tab[kc].to_numpy()), k
    rv = lab["rv"].to_numpy()
    assert (np.abs(lab["c"] + lab["ell"] + lab["pprime"] + lab["u"] - lab["rv"]).to_numpy() / rv).max() <= 1e-13
    assert (np.abs(lab["p"] - lab["ell"] - lab["pprime"]).to_numpy() / rv).max() <= 1e-13 and (lab["ell"] >= -1e-12 * rv).all()
    first = int(np.argmax(lab["n_cov"].to_numpy() > 0))
    assert (lab["ell_s"].isna().to_numpy() == (np.arange(len(lab)) < first + 252)).all()
    feat, cm = pd.read_parquet(T.FEAT), CMF.load_feat()
    for sfx in ("", "_p", "_s"):
        assert np.nanmax(feat["sL" + sfx].to_numpy() - cm["sp"].to_numpy()) <= 1e-12       # ŝ_L ≤ ŝ_p
    assert np.array_equal(feat.to_numpy(float), T.build_feat(lab, cm).to_numpy(float), equal_nan=True)


def test_real_c0_csv_verdict_from_table_and_checkpoint_key():
    t = pd.read_csv(CHK.C0_CSV, float_precision="round_trip")
    v = dict(zip(t["item"], t["value"]))
    a, b, c = T.verdict(t)
    assert (v["C0a"], v["C0b"], v["C0"]) == (float(a), float(b), float(c))
    lab = pd.read_parquet(T.LABELS)
    s0 = (lab.index >= "2015-01-05") & (lab.index <= "2017-12-29") & (lab["n_cov"] >= 10)
    assert v["n_S0"] == s0.sum() and lab.index[s0][-1] < pd.Timestamp("2018-01-01")
    import json
    k = json.loads(CHK.CKPT.read_text(encoding="utf-8"))[CHK.KEY]
    assert k["c0"] == c and k["a_bar"] == v["a_bar"] and k["csv_sha256"] == sha(CHK.C0_CSV) and k["labels_sha256"] == sha(T.LABELS)


def test_check_and_check_c0_only_read(tmp_path, monkeypatch):
    before = {p: sha(p) for p in SRC}
    new = {}
    for p in SRC:
        q = tmp_path / p.name
        shutil.copy(p, q)
        new[p] = q
    lab_p, feat_p, csv_p, md_p, ck_p = SRC
    monkeypatch.setattr(T, "LABELS", new[lab_p])
    monkeypatch.setattr(T, "FEAT", new[feat_p])
    monkeypatch.setattr(CHK, "C0_CSV", new[csv_p])
    monkeypatch.setattr(CHK, "DATA_MD", new[md_p])
    monkeypatch.setattr(CHK, "CKPT", new[ck_p])
    monkeypatch.setattr(CHK, "OUT", [new[lab_p], new[feat_p], new[csv_p], new[md_p]])
    snap = {q: (sha(q), q.stat().st_mtime_ns) for q in new.values()}
    assert CHK.check() == []                                                              # D.G1 на выходах автора
    assert CHK.check_c0() == []                                                           # D.G4
    assert {q: (sha(q), q.stat().st_mtime_ns) for q in new.values()} == snap              # ни байта, ни mtime
    assert sorted(x.name for x in tmp_path.iterdir()) == sorted(q.name for q in new.values())   # новых файлов нет
    assert {p: sha(p) for p in SRC} == before
