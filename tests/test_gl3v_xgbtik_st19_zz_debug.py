"""xgbtik st19: страж порядка в совместном прогоне — после тестов st19 общий K_SEL остаётся прежним (12), ступени листа не остаются в общем реестре пакета."""
from models_v2.gl3v.xgbtik import consts, st14_stages as S14


def test_shared_state_is_clean():
    assert S14.K_SEL == 12
    assert "T20c_5" not in consts.STAGES
