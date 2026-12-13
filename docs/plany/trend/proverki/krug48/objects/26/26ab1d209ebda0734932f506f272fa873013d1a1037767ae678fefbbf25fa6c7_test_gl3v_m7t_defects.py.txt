"""Р3-M7T2: дефекты `m7z`, найденные в Р3-M7T, исправлены автором (27.11); метки xfail сняты, мутанты ловятся. Список — `docs/otchety/gl3v/TEST_M7T.md`.

Д1: `nn3_report.n_own` отказывает (SystemExit) без регистрации своих id, как `gjr3_run.n_own`.
Д2: `gjr_close_run.sha_of` хэширует имя, длину и содержимое: перенос строки между файлами замыкания меняет `code_sha` (Д5).
Мутанты — копии модулей в scratchpad `gl3v/R3M7T2/` (`gl3v_m7t_helpers.mutant`).
"""
from __future__ import annotations

import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)

import pytest

import gl3v_m7t_helpers as H
from models_v2.gl3v.common import reestr
from models_v2.gl3v.m7z import gjr_close_run as CR, nn3_report

_N_OLD = '    if last < 0:\n        raise SystemExit("нет регистрации своих id NN3")'
_SHA_OLD = '        b, n = Path(f).read_bytes(), Path(f).name.encode()\n        h.update(len(n).to_bytes(8, "big") + n + len(b).to_bytes(8, "big") + b)'


def _foreign(monkeypatch):
    monkeypatch.setattr(reestr, "read", lambda *a, **k: [{"kind": "reg", "id": "M7r3.FOREIGN", "scope": "dev", "h": "1"}])
    monkeypatch.setattr(reestr, "n_prior", lambda *a, **k: 100)


def test_nn3_n_own_refuses_without_own_registration(monkeypatch):
    _foreign(monkeypatch)
    with pytest.raises(SystemExit):
        nn3_report.n_own()


def test_nn3_n_own_mutant_without_refusal_is_caught(monkeypatch):
    mod = H.mutant("nn3_report", _N_OLD, "    if last < 0:\n        pass")
    _foreign(monkeypatch)
    assert mod.n_own() == 100                          # мутант молчит: тест выше на нём падает
    with pytest.raises(SystemExit):
        nn3_report.n_own()


def _move_line(mod, tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("x = 1\ny = 2\n")
    b.write_text("z = 3\n")
    s0 = mod.sha_of([a, b])
    a.write_text("x = 1\n")
    b.write_text("y = 2\nz = 3\n")
    return s0, mod.sha_of([a, b])


def test_sha_of_changes_when_line_moves_between_files(tmp_path):
    s0, s1 = _move_line(CR, tmp_path)
    assert s1 != s0


def test_sha_of_mutant_without_boundaries_is_caught(tmp_path):
    mod = H.mutant("gjr_close_run", _SHA_OLD, "        h.update(Path(f).read_bytes())")
    s0, s1 = _move_line(mod, tmp_path)
    assert s1 == s0                                    # мутант не видит переноса: тест выше на нём падает
