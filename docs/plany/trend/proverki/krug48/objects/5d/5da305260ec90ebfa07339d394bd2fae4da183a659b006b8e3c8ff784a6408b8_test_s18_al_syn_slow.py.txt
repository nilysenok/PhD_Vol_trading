"""AL-SYN-T, T8 (медленный, `AL_SLOW=1`): реальный повтор r = 0 проверочного набора боевым путём `al_syn.one` → `al_rule.walk2` (разд. 5.6, 8; GATES_AL Y.G2, Y.G3).
Шпион записывает результат настоящего `walk2`; e, efr, q, qfr пересчитываются здесь независимой формулой на тех же F*, F и Y и сверяются со строкой повтора; если есть боевой `S_AL_SYN.csv` — строки повтора сверяются и с ним (только чтение).
Сторож `amd_guard` активен, `leaked() == []`; боевые CSV/CHECKPOINT/ALL_TRIALS до и после равны по sha256. Ничего не пишется."""
import hashlib
import os

import numpy as np
import pandas as pd
import pytest

import test_s18_al_syn_h as SH

pytestmark = pytest.mark.skipif(os.environ.get("AL_SLOW") != "1", reason="медленный: AL_SLOW=1")


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    SH.reset()


def test_real_repeat_r0_via_walk2_equals_independent_formula_guard_on_nothing_written(monkeypatch):
    from models_v2.s18 import al_rule, al_world, amd_guard
    S = SH.S()
    watch = [S.CSV, S.CKPT, S.T.CSV, S.ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in watch if p.exists()}
    amd_guard.install()
    amd_guard.reset()
    got, orig = {}, al_rule.walk2

    def spy(ctx, positions=None):
        res = orig(ctx, positions)
        got.setdefault("n", []).append(res)
        return res
    monkeypatch.setattr(al_rule, "walk2", spy)
    scen, r = "mem", 0
    o = S.one((scen, r))
    assert len(got["n"]) == len(SH.KINDS[scen]) and o["bad"] == []
    fs, y = np.exp(al_world.lnF_star(scen)), al_world.y_of(scen, "valid", r)
    for kind, res in zip(SH.KINDS[scen], got["n"]):
        for proc in ("old", "new"):
            df = res[proc]
            m = df["active"].to_numpy(bool)
            F, Ffr = df["F"].to_numpy()[m], df["F_fr"].to_numpy()[m]
            want = {"e": SH.ell_ref(fs[m], F).mean(), "efr": SH.ell_ref(fs[m], Ffr).mean(), "q": SH.ell_ref(y[m], F).mean(), "qfr": SH.ell_ref(y[m], Ffr).mean()}
            for k, v in want.items():
                assert o["f"]["%s.%s.%s" % (k, kind, proc)] == pytest.approx(v, rel=1e-10, abs=0), (kind, proc, k)
    assert o["f"]["e.AM.new"] != o["f"]["e.AMT.new"] and o["f"]["e.AM.new"] != o["f"]["efr.AM.new"]          # контроль силы: меры и ряды различимы
    assert amd_guard.installed() and amd_guard.leaked() == [] and amd_guard.READ_LOG
    if S.CSV.exists():
        csv = {k: v for k, v, _ in pd.read_csv(S.CSV, dtype=str).itertuples(index=False)}
        for k, v, _ in S.rep_rows(o):
            if k in csv:
                assert csv[k] == repr(float(v)), k
    assert {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in watch if p.exists()} == before
