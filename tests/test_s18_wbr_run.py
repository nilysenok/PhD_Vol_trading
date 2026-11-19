"""W15-BR, тестировщик: эффектные проверки `wbr_walk.run` / `check` (OUT, load, rck подменены) и их мутанты (копии в tmp_path).
Вынесено из `test_s18_wbr_walk.py` (лимит 500 строк) без изменения содержания проверок; мир и кэш — из того же модуля.
Боевые выходы / склад / реестр не трогаются."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import s18_wbr_helpers as H
from models_v2.s18 import wbr_walk as BW
from models_v2.s18 import wf_data as WFD
from test_s18_wbr_walk import D0, VARS, eff_world

guard = H.guard
CAUGHT = H.CAUGHT


def _noreg(mp, W):
    mp.setattr(W.REG, "require", lambda team, cfg, trials=None: None)


def a_run_registry(W, mp, tmp):
    mp.setattr(W, "OUT", tmp)
    mp.setattr(W.REG, "require", lambda team, cfg, trials=None: (_ for _ in ()).throw(SystemExit("нет в реестре")))
    mp.setattr(W, "load", lambda: (_ for _ in ()).throw(AssertionError("данные прочитаны до реестра")))
    H.expect_refuse(lambda: W.run("wbr1"), "run без регистрации")
    assert not any(tmp.iterdir()), "запись без регистрации"


def a_run_overwrite(W, mp, tmp):
    mp.setattr(W, "OUT", tmp)
    _noreg(mp, W)
    (tmp / "W15-BR1.parquet").write_bytes(b"x")
    mp.setattr(W, "load", lambda: (_ for _ in ()).throw(AssertionError("перезапись: данные прочитаны")))
    H.expect_refuse(lambda: W.run("wbr1"), "повторная запись")
    assert (tmp / "W15-BR1.parquet").read_bytes() == b"x", "файл изменён"


def _flow(W, mp, tmp, mode):
    Ds = eff_world()
    ref = pd.DataFrame({"d": Ds["d"], "t_plus": Ds["tp"], "rv": Ds["x"]["rv"].to_numpy() * (1.0 if mode != "ref" else 1.01)})
    rk = tmp / "rck.parquet"
    ref.to_parquet(rk)
    mp.setattr(WFD, "RCK", rk)
    mp.setattr(W, "OUT", tmp / "o")
    _noreg(mp, W)
    mp.setattr(W, "load", lambda: Ds)
    if mode == "nan":
        orig = W.assemble
        mp.setattr(W, "assemble", lambda *a, **k: orig(*a, **k).assign(F=lambda d: d["F"].where(d.index != 5, np.nan)))
    if mode == "prop":
        mp.setattr(W.SW, "_prop_bad", lambda D, p: ["подложено"])
    if mode == "ok":
        df = W.run("wbr1")
        f = tmp / "o" / "W15-BR1.parquet"
        assert f.exists() and len(pd.read_parquet(f)) == len(Ds["d"]) and np.isfinite(df["F"]).all(), "запись"
        assert sorted(p.name for p in (tmp / "o").iterdir() if p.is_file()) == ["W15-BR1.parquet"], "лишние файлы в верхнем каталоге выходов"
        H.expect_refuse(lambda: W.run("wbr1"), "повтор")
        return
    H.expect_refuse(lambda: W.run("wbr1"), "run при режиме " + mode)
    assert not (tmp / "o" / "W15-BR1.parquet").exists(), "запись до отказа (№ 174)"
    assert not list((tmp / "o").rglob("*.parquet")), "временный файл записан до отказа (№ 174)"


def a_run_ok(W, mp, tmp):
    _flow(W, mp, tmp, "ok")


def a_run_ref(W, mp, tmp):
    _flow(W, mp, tmp, "ref")


def a_run_finite(W, mp, tmp):
    _flow(W, mp, tmp, "nan")


def a_run_prop(W, mp, tmp):
    _flow(W, mp, tmp, "prop")


def a_run_unknown(W, mp, tmp):
    mp.setattr(W, "OUT", tmp)
    _noreg(mp, W)
    H.expect_refuse(lambda: W.run("wbr9"), "run неизвестного варианта")


def a_check_readonly(W, mp, tmp):
    mp.setattr(W, "OUT", tmp)
    mp.setattr(W, "syn_frame", lambda: D0())
    before = sorted(p.name for p in tmp.rglob("*"))
    bad = W.check()
    assert sorted(p.name for p in tmp.rglob("*")) == before, "--check записал файл (№ 123)"
    assert bad == [], "честный check не пуст: %s" % bad[:2]


def a_check_prop(W, mp, tmp):
    mp.setattr(W, "OUT", tmp)
    mp.setattr(W, "syn_frame", lambda: D0())
    mp.setattr(W.SW, "_prop_bad", lambda D, p: ["подложено"])
    assert W.check(), "check не видит нарушения свойства уровня"


def a_check_saved(W, mp, tmp):
    Ds = eff_world()
    rk = tmp / "rck.parquet"
    pd.DataFrame({"d": Ds["d"], "t_plus": Ds["tp"], "rv": Ds["x"]["rv"].to_numpy()}).to_parquet(rk)
    mp.setattr(WFD, "RCK", rk)
    mp.setattr(W, "OUT", tmp / "o")
    _noreg(mp, W)
    mp.setattr(W, "load", lambda: Ds)
    for v in VARS:
        W.run(v)
    before = {p.name: p.read_bytes() for p in (tmp / "o").rglob("*") if p.is_file()}
    assert W.check() == [], "честный check записанных рядов не пуст"
    assert {p.name: p.read_bytes() for p in (tmp / "o").rglob("*") if p.is_file()} == before, "--check изменил файлы"
    f = tmp / "o" / "W15-BRw.parquet"
    df = pd.read_parquet(f)
    df.loc[10, "F"] *= 1.0 + 1e-9
    df.to_parquet(f)
    assert any("записанный ряд" in b for b in W.check()), "check не видит подмены записанного ряда (побитно)"


EFF = {
    "BRw-m31_run_bez_reestra": ([('REG.require("BR", spec(var)["id"])', "pass")], a_run_registry),
    "BRw-m32_run_perezapisyvaet": ([("if f.exists():", "if False:")], a_run_overwrite),
    "BRw-m33_run_bez_sverki_rck": ([("if len(df) != WFD.N_D or not all(", "if False and not all(")], a_run_ref),
    "BRw-m34_run_bez_konechnosti": ([('if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):', "if False:")], a_run_finite),
    "BRw-m35_run_bez_svojstva_urovnya": ([("    bad = SW._prop_bad(D, parts)\n    if bad:", "    bad = []\n    if bad:")], a_run_prop),
    "BRw-m36_check_pishet_fajl": ([("    bad = []\n    saved = {v: OUT", '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "x.txt").write_text("1")\n    bad = []\n    saved = {v: OUT')], a_check_readonly),
    "BRw-m37_check_bez_svojstva": ([('bad += ["[%s] %s %s" % (name, v, b) for b in SW._prop_bad(Ds, parts)]', "bad += []")], a_check_prop),
    "BRw-m38_run_pishet_do_otkaza": ([("    df = assemble(D, var, parts)\n    ref =", '    df = assemble(D, var, parts)\n    OUT.mkdir(parents=True, exist_ok=True)\n    df.to_parquet(OUT / (VARS[var]["id"] + ".parquet"))\n    ref =')], a_run_ref),
    "BRw-m39_check_ne_sveryaet_zapisannoe": ([("        bad += [] if same else", "        bad += [] if True else")], a_check_saved),
    "BRw-m40_run_bez_proverki_variant": ([('    if var not in VARS:\n        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))\n', "")], a_run_unknown),
}
HON_EFF = [a_run_registry, a_run_overwrite, a_run_ok, a_run_ref, a_run_finite, a_run_prop, a_run_unknown, a_check_readonly, a_check_prop, a_check_saved]


@pytest.mark.parametrize("c", HON_EFF, ids=lambda f: f.__name__)
def test_honest_effect(tmp_path, monkeypatch, c):
    c(BW, monkeypatch, tmp_path)


@pytest.mark.parametrize("k", list(EFF), ids=list(EFF))
def test_effect_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = EFF[k]
    W = H.mutant(tmp_path, "wbr_walk", pairs)
    with pytest.raises(CAUGHT):
        check(W, monkeypatch, tmp_path)
