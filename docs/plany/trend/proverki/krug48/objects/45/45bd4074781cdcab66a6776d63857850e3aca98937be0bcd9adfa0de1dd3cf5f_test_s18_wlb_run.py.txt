"""W15-LB, тестировщик: запись `wlb_walk.run` (реестр до чтения, повтор, сверка с rck, запись до отказа № 174, тождество месяца, конечность F), `--check` только читает (№ 123) и ловит подмену ряда.
Всё на tmp_path: `OUT`, `WFD.RCK`, `LD.load`, `REG.require` подменены (боевые выходы W15 и реестр не трогаются); кадр — синтетика seed 85600 над W9."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import s18_wlb_helpers as H
from models_v2.s18 import wlb_walk as WW0

guard = H.guard
CAUGHT = H.CAUGHT + (ValueError, np.linalg.LinAlgError, IndexError, KeyError)


class Run:
    def __init__(self, W, mp, tmp, reg_ok=True):
        self.W, self.tmp = W, tmp
        D0 = H.world("null", H.SEED_NULL)
        self.D = dict(D0, x=D0["x"].assign(rv=D0["rv"]))
        self.loaded = []
        self.out = tmp / "out"
        pd.DataFrame({"d": self.D["x"]["d"].to_numpy(), "t_plus": self.D["x"]["t_plus"].to_numpy(), "rv": self.D["rv"]}).to_parquet(tmp / "rck.parquet")
        mp.setattr(W, "OUT", self.out)
        mp.setattr(W.WFD, "RCK", tmp / "rck.parquet")
        mp.setattr(W.LD, "load", lambda: self.loaded.append(1) or self.D)

        def deny(team, cfg):
            raise SystemExit("нет в реестре")
        mp.setattr(W.REG, "require", (lambda team, cfg: None) if reg_ok else deny)

    def files(self):
        return sorted(str(p.relative_to(self.out)) for p in self.out.rglob("*")) if self.out.exists() else []


def r_refuse_before_read(W, mp, tmp):
    r = Run(W, mp, tmp, reg_ok=False)
    H.expect_refuse(lambda: W.run("lb1"), "run без регистрации")
    assert not r.loaded and r.files() == [], "данные читались / файлы записаны до отказа регистрации (№ 174)"


def r_repeat(W, mp, tmp):
    r = Run(W, mp, tmp)
    r.out.mkdir()
    (r.out / "W15-LB1.parquet").write_text("x")
    H.expect_refuse(lambda: W.run("lb1"), "повторная запись")
    assert not r.loaded and (r.out / "W15-LB1.parquet").read_text() == "x", "перезапись при повторе"


def r_not_rck(W, mp, tmp):
    r = Run(W, mp, tmp)
    rv = r.D["rv"].copy()
    rv[10] *= 2
    pd.DataFrame({"d": r.D["x"]["d"].to_numpy(), "t_plus": r.D["x"]["t_plus"].to_numpy(), "rv": rv}).to_parquet(tmp / "rck.parquet")
    H.expect_refuse(lambda: W.run("lb1"), "rv ≠ rck")
    assert r.files() == [], "запись до отказа: %s" % r.files()


def r_write(W, mp, tmp):
    r = Run(W, mp, tmp)
    df = W.run("lb1")
    f = r.out / "W15-LB1.parquet"
    assert r.files() == ["W15-LB1.parquet", "_part"] and f.exists(), "состав записи: %s" % r.files()
    assert float(np.max(np.abs(np.log(pd.read_parquet(f)["F"].to_numpy() / H.oracle_F(r.D, "lb1"))))) < 1e-8, "записанный F ≠ независимому решению"
    assert len(df) == W.WFD.N_D and np.isfinite(df["F"]).all()
    H.expect_refuse(lambda: W.run("lb1"), "повтор после записи")
    H.expect_refuse(lambda: W.run("lbx"), "запись неизвестного варианта")


def r_id(W, mp, tmp):
    """Нарушенная калибровка множителя на своих данных → отказ без записи (LB1 и LBd)."""
    r = Run(W, mp, tmp)
    orig = W.QM.fit_point

    def bad(X, U, lam):
        th = orig(X, U, lam)
        th[0] += 0.01
        return th
    mp.setattr(W.QM, "fit_point", bad)
    for v in ("lb1", "lbd"):
        H.expect_refuse(lambda: W.run(v), "%s: калибровка нарушена на 1 %%" % v)
    assert r.files() == [], "запись при нарушенной калибровке: %s" % r.files()


def r_finite(W, mp, tmp):
    r = Run(W, mp, tmp)
    orig = W.assemble

    def nan_F(D, var, parts):
        df = orig(D, var, parts)
        df.loc[7, "F"] = np.nan
        return df
    mp.setattr(W, "assemble", nan_F)
    H.expect_refuse(lambda: W.run("lb1"), "F с NaN")
    assert r.files() == [], "запись при NaN: %s" % r.files()


def r_check_readonly(W, mp, tmp):
    Run(W, mp, tmp)
    mp.setattr(W, "syn_frame", lambda: H.frame())
    assert W.check() == [], "честная проверка на синтетике отказала"
    assert not (tmp / "out").exists(), "--check создал выходной каталог (№ 123)"


def r_check_tamper(W, mp, tmp):
    r = Run(W, mp, tmp)
    for v in W.VARS:
        W.run(v)
    assert W.check() == [], "честная сверка записанного отказала"
    f = r.out / "W15-LBc.parquet"
    df = pd.read_parquet(f)
    df.loc[1000, "F"] *= 1 + 1e-9
    df.to_parquet(f)
    assert W.check(), "подмена записанного ряда не замечена --check"


def r_main_rc(W, mp, tmp):
    H.expect_refuse(lambda: W.main(["--run"]), "--run без варианта")
    mp.setattr(W, "check", lambda: ["x"])
    assert W.main(["--check"]) == 1, "--check с расхождением вернул 0"
    mp.setattr(W, "check", lambda: [])
    assert W.main(["--check"]) == 0
    assert W.main([]) == 2, "main без аргументов вернул не 2"


RUN = [r_refuse_before_read, r_repeat, r_not_rck, r_write, r_id, r_finite, r_check_readonly, r_check_tamper, r_main_rc]
_F = '    ref = pd.read_parquet(WFD.RCK'
RUN_MUT = {
    "TR-m01_bez_proverki_reestra": ([('REG.require("LB", spec(var)["id"])', "pass")], r_refuse_before_read),
    "TR-m02_reestr_posle_chteniya": ([('    REG.require("LB", spec(var)["id"])       # реестр до прогона — до чтения данных\n', ""), ("    D = LD.load()\n    parts = walk(D, var)", '    D = LD.load()\n    REG.require("LB", spec(var)["id"])\n    parts = walk(D, var)')], r_refuse_before_read),
    "TR-m03_povtor_razreshyon": ([("if f.exists():\n        raise", "if False:\n        raise")], r_repeat),
    "TR-m04_bez_sverki_s_rck": ([("if len(df) != WFD.N_D or not all(", "if False and not all(")], r_not_rck),
    "TR-m05_zapis_do_otkaza": ([(_F, '    (OUT / "_part").mkdir(parents=True, exist_ok=True)\n    df.to_parquet(OUT / "x.parquet")\n' + _F)], r_not_rck),
    "TR-m06_proverka_pishet": ([("    bad = []\n    saved =", '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "leak.txt").write_text("x")\n    bad = []\n    saved =')], r_check_readonly),
    "TR-m07_sverka_zapisannogo_otklyuchena": ([('bad += [] if same else ["%s: записанный ряд ≠ повторный walk" % VARS[v]["id"]]', "pass")], r_check_tamper),
    "TR-m08_zapis_neizvestnogo_varianta": ([("    if var not in VARS:", "    if False:")], r_write),
    "TR-m09_tozhdestvo_mesyaca_snyato": ([('if spec(var)["mult"] not in ("cond", "direct"):', "if True:")], r_id),
    "TR-m10_dopusk_tozhdestva_1e_minus_1": ([("TOL_ID = 1e-10", "TOL_ID = 1e-1")], r_id),
    "TR-m11_konechnost_F_snyata": ([('if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):', "if False:")], r_finite),
    "TR-m12_vremennyj_fajl_na_verhnem_urovne": ([('(OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)\n    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")', 'OUT.mkdir(parents=True, exist_ok=True)\n    tmp = OUT / (VARS[var]["id"] + ".tmp.parquet")')], r_write),
    "TR-m13_check_vsegda_0": ([('return 1 if bad else 0\n    print(__doc__)', 'return 0\n    print(__doc__)')], r_main_rc),
}


@pytest.mark.parametrize("c", RUN, ids=lambda f: f.__name__)
def test_honest_run(tmp_path, monkeypatch, c):
    c(WW0, monkeypatch, tmp_path)


def test_control_copy_clean(tmp_path, monkeypatch):
    W = H.mutant(tmp_path, "wlb_walk", [], "ctl")
    for c in RUN:
        (tmp_path / c.__name__).mkdir()
        with monkeypatch.context() as mp:
            c(W, mp, tmp_path / c.__name__)


@pytest.mark.parametrize("k", list(RUN_MUT), ids=list(RUN_MUT))
def test_run_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = RUN_MUT[k]
    W = H.mutant(tmp_path, "wlb_walk", pairs)
    with pytest.raises(CAUGHT):
        check(W, monkeypatch, tmp_path)
