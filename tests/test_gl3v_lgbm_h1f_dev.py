"""В4-H1F: dev-часть полного прогона = dev-прогон побитно (PIT в масштабе), `--dev-equal` и его отметка. Синтетика.

Мутанты: признак видит будущее (окно объёма вперёд); K1p шага Y берёт ES шага Y+1 — равенство «полный ↔ dev» ломается (honest — равно).
"""
import json

import numpy as np
import pytest
from test_gl3v_lgbm_h1f_syn import DEV, NAME, FakeEnv, feats_of, make_inp, mutant, sp_small, world  # noqa: F401

from models_v2.gl3v.lgbm_h1a import vol
from models_v2.gl3v.lgbm_h1f import dev_equal, devcmp, pipe, spec


def prefix_diff(w, F_fn=None, post=None, monkeypatch=None):
    """diff(полный прогон, dev-прогон на панели ≤ 2021-12-31) на dev-окне; `F_fn` — функция признаков, `post` — подменённый модуль `t3.post`."""
    if post is not None:
        monkeypatch.setattr(pipe, "post", post)
    fn = F_fn or vol.volume_feats
    c, sp = w["c"], w["sp"]
    full = pipe.run(c, w["inp_full"], feats_of(w["P"], fn), sp, spec.STEPS_FULL, 3)
    dev = pipe.run(c, w["inp_dev"], feats_of(w["Pd"], fn), sp, spec.STEPS_DEV, 3)
    return devcmp.diff(full, dev, devcmp.dev_keys(w["inp_full"][0]))


def test_honest_full_run_dev_part_equals_dev_run_bitwise(world):
    d = devcmp.diff(world["mine_full"], world["saved"], devcmp.dev_keys(world["inp_full"][0]))
    assert d["ok"] and d["max_dln_f"] == 0.0 and d["keys_equal"] and all(v == 0.0 for v in d["parts"].values())
    assert set(d["parts"]) == set(devcmp.PARTS)


def test_diff_known_answer_perturbation_and_key_mismatch(world):
    saved = world["saved"]
    mine = {k: {s: f.copy() for s, f in v.items()} for k, v in saved.items() if k != "meta"}
    assert devcmp.diff(mine, saved)["ok"]
    mine["chain"][43].loc[mine["chain"][43].index[3], "f"] *= 1 + 1e-12
    d = devcmp.diff(mine, saved)
    assert not d["ok"] and d["parts"]["chain"] > 0 and not d["bitwise"]
    mine["chain"][43] = saved["chain"][43].iloc[:-1]
    assert not devcmp.diff(mine, saved)["keys_equal"]


def test_mutant_feature_sees_future_breaks_equality(world, monkeypatch):
    assert prefix_diff(world)["ok"]
    bad = mutant("models_v2.gl3v.lgbm_h1a.vol", (".shift(1)", ".shift(-25)"))  # окно целиком в будущем: хвост dev-панели видит 2022+ в полном прогоне
    assert not prefix_diff(world, F_fn=bad.volume_feats)["ok"]


def test_mutant_k1p_uses_next_step_breaks_equality(world, monkeypatch):
    bad = mutant("models_v2.gl3v.t3.post", ('prev = es[es["step"] == Y - 1]', 'prev = es[es["step"] == Y + 1]'))
    assert not prefix_diff(world, post=bad, monkeypatch=monkeypatch)["ok"]


class DevEnv(FakeEnv):
    """Среда dev-equal: вход — dev-панель, шаги 2017–2021; «проверенные ряды» — переданные."""

    def __init__(self, w, saved):
        super().__init__(w)
        self.years, self._saved = spec.STEPS_DEV, saved

    def inputs(self, c):
        return self.w["inp_dev"], self.w["F_dev"]

    def saved(self, c):
        return self._saved


def mark_path(out):
    return spec.paths(spec.CANDS[NAME], out)["mark"]


def test_dev_equal_writes_mark_with_sha_on_success(world, tmp_path, monkeypatch):
    from dataclasses import replace

    m17 = devcmp.m17_dev_of(world["saved"]["ens"])
    monkeypatch.setitem(spec.CANDS, NAME, replace(world["c"], m17_dev=m17))
    r = dev_equal.run(NAME, DevEnv(world, world["saved"]), out=tmp_path, sha="s" * 64)
    assert r["ok"] and r["max_dln_f"] == 0.0 and abs(r["m17_dev"] - m17) == 0
    d = json.loads(mark_path(tmp_path).read_text(encoding="utf-8"))
    assert d["code_sha256"] == "s" * 64 and d["ok"] is True and d["candidate"] == NAME


def test_dev_equal_failure_writes_no_mark(world, tmp_path, monkeypatch):
    from dataclasses import replace
    m17 = devcmp.m17_dev_of(world["saved"]["ens"])
    monkeypatch.setitem(spec.CANDS, NAME, replace(world["c"], m17_dev=m17))
    bad = {k: {s: f.copy() for s, f in v.items()} for k, v in world["saved"].items() if k != "meta"}
    bad["tr_raw"][44].loc[bad["tr_raw"][44].index[0], "f"] *= 1.001
    r = dev_equal.run(NAME, DevEnv(world, bad), out=tmp_path, sha="s" * 64)
    assert not r["ok"] and r["max_dln_f"] > 0 and not mark_path(tmp_path).exists()


def test_dev_equal_wrong_expected_m17_is_failure(world, tmp_path, monkeypatch):
    from dataclasses import replace
    monkeypatch.setitem(spec.CANDS, NAME, replace(world["c"], m17_dev=devcmp.m17_dev_of(world["saved"]["ens"]) + 1e-4))
    r = dev_equal.run(NAME, DevEnv(world, world["saved"]), out=tmp_path, sha="s" * 64)
    assert r["max_dln_f"] == 0.0 and not r["ok"] and not mark_path(tmp_path).exists()
