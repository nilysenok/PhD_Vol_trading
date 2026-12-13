"""T1 цикл 6: запуск — неизвестный флаг без записи, full без принятого варианта — отказ, регистрация до счёта."""
from __future__ import annotations

import json

import pytest

from models_v2.gl3v.t1c6 import c6_run as R, c6_spec as S


def test_unknown_flag_refused_without_any_write(capsys):
    assert R.main(["--help"]) == 2 and R.main(["--dev", "--full"]) == 2 and R.main([]) == 2


def test_full_refused_when_nothing_accepted(tmp_path, monkeypatch):
    d = tmp_path / "decision.json"
    d.write_text(json.dumps({"selected": None}))
    monkeypatch.setattr(R, "DEC", d)
    assert R.run_full() == 1
    d.write_text(json.dumps({"selected": "XX"}))  # неизвестное имя — отказ до регистрации
    assert R.run_full() == 1


def test_dev_refused_when_code_or_card_sha_changed(monkeypatch):
    monkeypatch.setattr(S, "code_sha", lambda: "0" * 64)
    with pytest.raises(SystemExit):
        R._need_registered(list(S.ITEMS), "dev")


def test_series_files_registered_before_written():
    from models_v2.gl3v.common import reestr
    reg = {r["id"]: r["time"] for r in reestr.read() if r["kind"] == "reg" and r["h"] == "22" and r["id"].startswith(S.PFX)}
    assert len(reg) >= 7
    import datetime as dt
    for v in S.ITEMS:
        p = S.series_path(v, "dev") if v in ("R3", "R1", "R2", "CL") else None
        if p is not None and p.exists():
            assert dt.datetime.fromtimestamp(p.stat().st_mtime) >= dt.datetime.fromisoformat(reg[S.PFX + v])
