"""Тестировщик OR (Ж-306): реальные сохранённые ряды — независимый счёт, `--check` только читает (класс № 204 г), запись и отказ — в каталог scratchpad."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import dre_orc as M
from tests import s18_dre_orc_helpers as H
from tests import s18_dre_orc_real_helpers as R


@pytest.fixture(scope="module")
def res():
    return M.compute()


def test_q_ryadov_raven_RG_MAIN_do_12_znakov(res):
    I = R.indep()
    m = pd.read_csv(R.ROOT / M.MAIN, comment="#")
    rg = m[m["series"] == "RG-e"].set_index("base")
    ref = {H.RG: rg.loc["W15-DRe", "qlike_h"], H.DRE: rg.loc["W15-DRe", "qlike_b"], H.W9: rg.loc["W9-U1n", "qlike_b"], "K2": rg.loc["K2", "qlike_b"], "K3": rg.loc["K3", "qlike_b"]}
    got = dict(I["q"], K2=I["qb"][0], K3=I["qb"][1])
    for k, v in ref.items():
        assert float("%.12g" % got[k]) == float(v), k
    t = res["table"].set_index("series")
    for k in (H.W9, H.DRE, H.RG):
        assert float("%.12g" % t.loc[k, "q"]) == float(ref[k])


def test_porogi_ravny_OSNOVA_do_1e12(res):
    for k, v in R.OSNOVA.items():
        assert abs(res["thr"][k] - v) <= 1e-12
    I = R.indep()
    assert max(abs(R.expected_thr(I)[k] - v) for k, v in R.OSNOVA.items()) <= 1e-12


def test_realnye_tablicy_raven_nezavisimomu_schetu(res):
    R.real_checks(res)
    assert len(res["days"]) == 44 and len(res["table"]) == 5


def test_porjadok_i_z_neotricatelno_na_realnyh_dannyh():
    I = R.indep()
    for nm in (H.ORC, H.ORI):
        assert (I["lrg"] - I["lc"][nm]).min() >= 0, nm
    assert (I["lc"][H.ORI] <= I["lc"][H.ORC] + 1e-15).all() and (I["lc"][H.ORC] <= np.minimum(I["l0"], I["le"]) + 1e-15).all()
    q = I["q"]
    assert q[H.ORI] <= q[H.ORC] <= min(q[H.W9], q[H.DRE]) and q[H.ORC] <= q[H.RG]
    eq = I["F0"] == I["Fe"]
    assert eq.sum() > 0 and np.array_equal(I["lc"][H.ORC][eq].view(np.int64), I["l0"][eq].view(np.int64)) and np.array_equal(I["lc"][H.ORI][eq].view(np.int64), I["l0"][eq].view(np.int64))


def test_priznaki_dnej_raveny_features(res, monkeypatch):
    cap = {}
    orig = M.FE.features
    monkeypatch.setattr(M.FE, "features", lambda A: (cap.setdefault("A", A), orig(A))[1])
    r2 = M.compute()
    R.feat_check(r2, cap)


def test_podpis_i_otchet_iz_tablic(res):
    tx = M.texts(res)
    R.sign_checks(res, tx)
    rep = tx["OR_REPORT.md"]
    for o in res["table"].itertuples():
        assert ("%.6f" % o.q).replace(".", ",") in rep


def test_fajly_na_diske_ravny_pereschetu_i_check_chitaet_tolko():
    before = R.snapshot()
    assert M.check() == []
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.dre_orc", "--check"], cwd=R.ROOT, capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.startswith("OK"), p.stdout + p.stderr
    assert R.snapshot() == before, "--check изменил файлы"


def test_check_vidit_podmenu_chisla_v_kopii(tmp_path, monkeypatch):
    for f in R.OUTD.iterdir():
        if f.name != "GATES_OR.md":
            (tmp_path / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(M, "OUT", str(tmp_path))
    assert M.check() == []
    for name, old in (("OR_REPORT.md", "0,201448"), ("OR_TABLE.csv", "0.201448481958"), ("OR_ZAPAS.csv", "need"), ("OR_DAYS.csv", "OR-i,2,")):
        p = tmp_path / name
        s = p.read_text(encoding="utf-8")
        assert old in s, (name, old)
        p.write_text(s.replace(old, old[:-1] + ("9" if old[-1] != "9" else "8"), 1), encoding="utf-8")
        assert any(name in b for b in M.check()), "подмена в %s не поймана" % name
        p.write_text(s, encoding="utf-8")
    assert M.check() == []


def test_check_kotoryj_pishet_lovitsya_snimkom(tmp_path, monkeypatch):
    for f in R.OUTD.iterdir():
        (tmp_path / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    old = "    before, res = _hashes(ps), compute(ps)\n    bad = []"
    Mod = H.load_mut("check_pishet", "dre_orc.py", old, old + '\n    (ps.root / OUT / "SIDE.tmp").write_text("x")')
    monkeypatch.setattr(M, "OUT", str(tmp_path))
    monkeypatch.setattr(Mod, "OUT", str(tmp_path))
    s0 = R.dir_snap(tmp_path)
    M.check()
    assert R.dir_snap(tmp_path) == s0, "честный check изменил каталог"
    Mod.check()
    assert R.dir_snap(tmp_path) != s0, "снимок не видит запись мутанта"


def test_write_otkaz_do_zapisi_pri_inom_soderzhimom(tmp_path, monkeypatch):
    before = R.snapshot()
    monkeypatch.setattr(M, "OUT", str(tmp_path))
    M.write()
    s1 = R.dir_snap(tmp_path)
    assert sorted(s1) == ["OR_DAYS.csv", "OR_REPORT.md", "OR_TABLE.csv", "OR_ZAPAS.csv"]
    assert all((tmp_path / n).read_text(encoding="utf-8") == (R.OUTD / n).read_text(encoding="utf-8") for n in s1), "запись ≠ файлам в docs"
    M.write()
    assert R.dir_snap(tmp_path) == s1
    p = tmp_path / "OR_TABLE.csv"
    p.write_text(p.read_text(encoding="utf-8") + "# иное\n", encoding="utf-8")
    s2 = R.dir_snap(tmp_path)
    with pytest.raises(SystemExit, match="отказ до записи"):
        M.write()
    assert R.dir_snap(tmp_path) == s2, "после отказа файлы изменились"
    assert R.snapshot() == before
