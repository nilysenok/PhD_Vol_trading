"""L0-T: CLI проверок L0 (check): коды возврата на реальных данных; без флага — отказ."""
from __future__ import annotations

import gl3v_helpers as H
import pytest


@pytest.mark.parametrize("flag", ["--scope-guard", "--wf-guard", "--data-modes", "--repro", "--diss-repro"])
def test_check_cli_passes(flag, capsys):
    check = H.real("check")
    assert check.main([flag]) == 0
    out = capsys.readouterr().out
    assert "ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" in out and "FAIL" not in out


def test_check_cli_requires_a_flag():
    with pytest.raises(SystemExit) as e:
        H.real("check").main([])
    assert e.value.code == 2


def test_check_expect_collects_failures(capsys):
    check = H.real("check")
    fails: list = []
    check._expect(True, "ok", fails)
    check._expect(False, "bad", fails)
    assert fails == ["bad"] and "FAIL bad" in capsys.readouterr().out
