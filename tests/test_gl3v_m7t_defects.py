"""Р3-M7T: найденные дефекты `m7z` — xfail strict (код не правится; станут XPASS после исправления). Список — `docs/otchety/gl3v/TEST_M7T.md`.

Д1: `nn3_report.n_own` не отказывает без регистрации своих id (у `gjr3_run.n_own` — отказ): тихий N = только прежние.
Д2: `gjr_close_run.sha_of` хэширует содержимое файлов без границ и имён: перенос строки между файлами замыкания не меняет `code_sha` (Д5, ключ = хэш кода).
"""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.m7z import gjr_close_run as CR, nn3_report


@pytest.mark.xfail(strict=True, reason="ДЕФЕКТ Р3-M7T-1: nn3_report.n_own без регистрации своих id возвращает n_prior молча (gjr3_run.n_own отказывает SystemExit)")
def test_nn3_n_own_refuses_without_own_registration(monkeypatch):
    monkeypatch.setattr(reestr, "read", lambda *a, **k: [{"kind": "reg", "id": "M7r3.FOREIGN", "scope": "dev", "h": "1"}])
    monkeypatch.setattr(reestr, "n_prior", lambda *a, **k: 100)
    with pytest.raises(SystemExit):
        nn3_report.n_own()


@pytest.mark.xfail(strict=True, reason="ДЕФЕКТ Р3-M7T-2: sha_of без границ файлов — перенос строки из a.py в b.py не меняет code_sha")
def test_sha_of_changes_when_line_moves_between_files(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("x = 1\ny = 2\n")
    b.write_text("z = 3\n")
    s0 = CR.sha_of([a, b])
    a.write_text("x = 1\n")
    b.write_text("y = 2\nz = 3\n")
    assert CR.sha_of([a, b]) != s0
