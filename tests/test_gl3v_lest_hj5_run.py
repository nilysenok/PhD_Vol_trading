"""LEST HJ5: регистрация до счёта и отказы запуска во временных каталогах (боевой реестр, ряды и выходы не трогаются, класс № 226 а).
Боевой реестр общий с другими листами копии, поэтому охрана сверяет только строки своих id (13 пар UPR12.HJ5.*). Сквозной прогон — `test_gl3v_lest_hj5_e2e.py`."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_hj5 import ctrl, run, spec as S

REAL_REG = reestr.REESTR
MINE = {s.rid for s in S.NEW_IDS}


def mine_in_real() -> list:
    return [(r["kind"], r["id"], r.get("time")) for r in reestr.read(REAL_REG) if r["id"] in MINE]


@pytest.fixture
def world(tmp_path, monkeypatch):
    before = mine_in_real()
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "ряды")
    monkeypatch.setattr(S, "RESULT", tmp_path / "rezultat")
    monkeypatch.setattr(S, "inputs_sha", lambda: "f" * 64)
    yield tmp_path
    assert mine_in_real() == before, "тест записал свои строки в боевой реестр"


def test_register_writes_13_pairs_before_any_series_and_refuses_repeat(world):
    ids = run.register()
    rows = reestr.read(S.REGISTRY)
    assert len(ids) == 13 == len(rows) and {r["id"] for r in rows} == MINE
    assert all(r["kind"] == "reg" and r["h"] == "5" and r["scope"] == "dev" and r["code_sha"] == S.code_sha() for r in rows)
    assert all(f"карточка {S.card_sha()[:16]}" in r["note"] for r in rows)
    reg0 = run.need_registered()
    assert reg0["pairs_after"] - reg0["pairs_before"] == 13 and reg0["n_after"] - reg0["n_before"] == 13
    with pytest.raises(reestr.RegistryError):
        run.register()


def test_register_refuses_when_series_already_exist(world):
    S.OUT.mkdir(parents=True)
    (S.OUT / "x.parquet").write_bytes(b"")
    with pytest.raises(SystemExit, match="только до рядов"):
        run.register()
    assert not S.REGISTRY.exists()


def test_run_refuses_without_registration(world):
    with pytest.raises(SystemExit, match="не все пары зарегистрированы"):
        run.run()
    assert not S.RESULT.exists() and not S.REGISTRY.exists()


def test_run_refuses_after_code_changed(world, monkeypatch):
    run.register()
    monkeypatch.setattr(S, "code_sha", lambda: "0" * 64)
    with pytest.raises(SystemExit, match="sha кода изменился"):
        run.run()
    assert not S.RESULT.exists()


def test_run_refuses_after_card_changed(world, monkeypatch):
    run.register()
    monkeypatch.setattr(S, "card_sha", lambda: "1" * 64)
    with pytest.raises(SystemExit, match="карточка изменена"):
        run.run()
    assert not S.RESULT.exists()


def test_unknown_flag_refuses_without_write(world):
    assert run.main(["--help"]) == 2 and run.main(["--chek"]) == 2
    assert not S.REGISTRY.exists() and not S.OUT.exists()


def test_run_stops_when_control_fails(world, monkeypatch):
    run.register()
    monkeypatch.setattr(ctrl, "run_all", lambda eng: {"К2": "РАСХОЖДЕНИЕ: S1 1e-3"})
    with pytest.raises(SystemExit, match="контроль воспроизведения не пройден"):
        run.run()
    assert not S.RESULT.exists() and not list(S.OUT.glob("*.parquet"))


def test_code_sha_covers_every_package_file_and_changes_with_content(tmp_path, monkeypatch):
    base = S.code_sha()
    fake = tmp_path / "pkg"
    fake.mkdir()
    for p in S.PKG.glob("*.py"):
        (fake / p.name).write_bytes(p.read_bytes())
    monkeypatch.setattr(S, "PKG", fake)
    assert S.code_sha() == base
    (fake / "crit.py").write_text((fake / "crit.py").read_text() + "\n# мутация\n")
    assert S.code_sha() != base
