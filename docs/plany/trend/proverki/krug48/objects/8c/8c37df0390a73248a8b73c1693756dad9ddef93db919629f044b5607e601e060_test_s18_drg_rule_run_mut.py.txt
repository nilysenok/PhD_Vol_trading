"""RG, T1: мутанты процесса `drg_rule` (CARD разд. 7: запись до отказа № 174, повторная запись иным содержимым, `--check` пишет № 123, сторож регистрации до чтения RV) — копии в scratchpad `rgt1/`."""
from __future__ import annotations

import pytest
import s18_drg_helpers as H
import s18_drg_run_helpers as U
import test_s18_drg_rule_run as T

from models_v2.s18 import drg_rule as R


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before


def must_refuse(fn):
    try:
        fn()
    except SystemExit:
        return
    raise AssertionError("не отказано")


def sc_order(M, mp, tmp):
    r = U.reg_state(tmp)
    U.break_state(r, "no_key")
    called = []
    T.bomb(mp, M, called)
    must_refuse(lambda: M.run(r, data=None, store=U.data(n=100)[1]))
    assert not called


def sc_write_before_refusal(M, mp, tmp):
    r = U.reg_state(tmp)
    D, st = U.data()
    T.corrupt_store_bit(D, st)
    T.patch(mp, M)
    must_refuse(lambda: M.run(r, data=D, store=st))
    assert not R.Paths(r).out.exists(), "до отказа что-то записано"


def sc_overwrite(M, mp, tmp):
    r = U.reg_state(tmp)
    D, st = U.data()
    T.patch(mp, M)
    ps = R.Paths(r)
    ps.out.mkdir(parents=True)
    other = R.build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["DRr"])["RG-e"].copy()
    other.loc[3, "F"] *= 2
    other.to_parquet(ps.series["RG-e"], index=False)
    before = U.sha(ps.series["RG-e"])
    must_refuse(lambda: M.run(r, data=D, store=st))
    assert U.sha(ps.series["RG-e"]) == before


def sc_check_writes(M, mp, tmp):
    r = U.reg_state(tmp)
    D, st = U.data()
    T.patch(mp, M)
    M.run(r, data=D, store=st)
    assert M.check(r, D) == []
    real, ck = M.build, R.Paths(r).ckpt
    mp.setattr(M, "build", lambda *a: (ck.write_text(ck.read_text(encoding="utf-8") + " ", encoding="utf-8"), real(*a))[1])
    assert any("не только читает" in m for m in M.check(r, D)), "запись в CHECKPOINT во время check не поймана"


def sc_check_tamper(M, mp, tmp):
    import pandas as pd
    r = U.reg_state(tmp)
    D, st = U.data()
    T.patch(mp, M)
    M.run(r, data=D, store=st)
    ps = R.Paths(r)
    f = pd.read_parquet(ps.series["RG-s"])
    f.loc[400, "F"] *= 1.0000001
    f.to_parquet(ps.series["RG-s"], index=False)
    assert any("RG-s" in m for m in M.check(r, D))


def sc_require(M, mp, tmp):
    M.require(M.Paths(U.reg_state(tmp / "ok")))             # честная регистрация с хвостовыми строками проходит
    for how in U.BREAKS:
        r = U.reg_state(tmp / how)
        U.break_state(r, how)
        must_refuse(lambda r=r: M.require(M.Paths(r)))


MUT = {
    "require_posle_load": ("run", sc_order, [("    require(ps)\n    D = data if data is not None else load(ps)", "    D = data if data is not None else load(ps)\n    require(ps)")]),
    "zapis_do_otkaza": ("run", sc_write_before_refusal, [('    bad = dx_bad(L, D["DRe"], D["W9"], ps.dx) + store_bad(',
                        '    ps.out.mkdir(parents=True, exist_ok=True)\n    build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["DRr"])["RG-e"].to_parquet(ps.series["RG-e"], index=False)\n    bad = dx_bad(L, D["DRe"], D["W9"], ps.dx) + store_bad(')]),
    "povtornaya_zapis_inym": ("run", sc_overwrite, [("return p.exists() and df.equals(pd.read_parquet(p))", "return p.exists()")]),
    "check_pishet_ne_lovitsya": ("check", sc_check_writes, [("[ps.ckpt, ps.trials, ps.reg,", "[ps.trials, ps.reg,")]),
    "check_ne_sverayet_fayl": ("check", sc_check_tamper, [('bad += ["%s: файл ≠ пересчёту" % i for i in IDS if not _same(fr[i], ps.series[i])]', "bad += []")]),
    "require_bez_admit": ("require", sc_require, [('if ad.get("admitted") is not True:', "if False:")]),
    "require_po_hvostu": ("require", sc_require, [('keep_default_na=False)["id"])', 'keep_default_na=False)["id"].tail(1))')]),
    "require_bez_reg_sha": ("require", sc_require, [('k.get("reg_sha256") == sha(ps.reg) and ', "")]),
    "require_bez_admit_sha": ("require", sc_require, [('elif isinstance(k, dict) and k.get("admit_sha256") != sha(ps.admit):', "elif False:")]),
}


@pytest.mark.parametrize("name", sorted(MUT))
def test_process_mutant_caught_and_honest_passes(name, tmp_path, monkeypatch):
    _, sc, pairs = MUT[name]
    sc(R, monkeypatch, tmp_path / "h")                     # честный модуль проходит сценарий
    monkeypatch.undo()
    M = H.mutant("drg_rule", pairs, name)
    with pytest.raises(H.CAUGHT):
        sc(M, monkeypatch, tmp_path / "m")
