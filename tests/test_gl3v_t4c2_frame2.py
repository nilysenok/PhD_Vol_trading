"""Р3-T4S: кадр ступеней цикла 2 (`frame2.with_states`) — шкала О / С, ln RV дня d своей шкалы, состояния, число строк. Склад M10 и панель — синтетика.

Мутации (копии в scratchpad R3T4S): ln RV_d шкалы С взят из панели О; цель шкалы С не заменена; пропуск e не заполнен нулём.
"""
import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4c2_helpers import caught, mutant, real, synth_frame
from tests.gl3v_t4c2_stage_helpers import channels  # noqa: F401  (подключает каталог мутантов R3T4S)

F = real("frame2")


def _inputs():
    fr = synth_frame(0, ("AAA", "BBB"))
    d = fr[["date", "ticker"]].drop_duplicates()
    rng = np.random.default_rng(1)
    m10 = d.assign(rvc=rng.uniform(1e-4, 2e-4, len(d)), e=1.0, xW=0.1, xWs=0.2, xWp=0.3, xD=0.4, xDr=0.5)
    m10 = m10[~((m10["ticker"] == "AAA") & (m10["date"] > "2021-12-20"))]  # AAA: последние даты без M10 -> e = 0 при слиянии
    pan = d.assign(rv_d0=rng.uniform(3e-4, 4e-4, len(d)))
    return fr, m10.reset_index(drop=True), pan


def test_scale_o_keeps_target_and_uses_panel_rv_d0():
    fr, m10, pan = _inputs()
    out = F.with_states(fr, "O", m10, pan)
    assert len(out) == len(fr) and np.array_equal(out["y"], fr["y"])
    rv = pan.set_index(["date", "ticker"])["rv_d0"].reindex(pd.MultiIndex.from_frame(out[["date", "ticker"]])).to_numpy()
    assert np.allclose(out["ln_rv0"], np.log(rv))
    assert (out.loc[(out["ticker"] == "AAA") & (out["date"] > "2021-12-20"), "e"] == 0).all() and out["e"].dtype.kind == "i"


def _check_c(m):
    fr, m10, pan = _inputs()
    out = m.with_states(fr, "C", m10, pan)
    r = m10.set_index(["date", "ticker"])["rvc"]
    key = pd.MultiIndex.from_frame(out[["date", "ticker"]])
    assert np.allclose(out["ln_rv0"], np.log(r.reindex(key).to_numpy())), "ln RV_d шкалы С не из rvc дня d"
    tgt = pd.MultiIndex.from_frame(out[["tp", "ticker"]])
    assert np.allclose(out["y"], m10.set_index(["date", "ticker"])["rvc"].reindex(tgt).to_numpy()), "цель шкалы С не rvc дня t⁺"


def test_scale_c_target_and_ln_rv0_from_rvc_and_mutations_caught():
    _check_c(F)
    m1 = mutant("frame2", ('out["ln_rv0"] = np.log(out["rvc"].to_numpy(float))', 'out["ln_rv0"] = np.log(out["rvc"].to_numpy(float)) + 0.5'), tag="ln_shift")
    assert caught(_check_c, m1)
    m2 = mutant("frame2", ("        fr = D.to_scale_c(fr, M.rvc_map(m10))\n", "        pass\n"), tag="target_not_c")
    assert caught(_check_c, m2), "цель шкалы С не заменена (мутант) не поймана"


def test_unknown_scale_refused():
    fr, m10, pan = _inputs()
    with pytest.raises(ValueError):
        F.with_states(fr, "X", m10, pan)
