"""HARJ-ITOG2: `--check` ничего не пишет и проходит на собранном итоге; расхождение в файле ловится (код возврата 1); неизвестный флаг — отказ без записи."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.harj_itog2 import i2_b11 as B, i2_komanda as K, i2_spec as S, i2_versiya as VR, i2_vyhody as V

pytestmark = pytest.mark.skipif(not (S.DOCS / "ITOG.md").exists(), reason="итог ещё не собран (`--out`)")


def snapshot_dir(root: Path) -> dict:
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(root.rglob("*")) if p.is_file()} if root.exists() else {}


def snapshot() -> dict:
    return snapshot_dir(S.DOCS) | snapshot_dir(S.OUT)


@pytest.fixture(scope="module")
def built():
    return V.build()


ROWS_REL = Path("data/regen/gl3v/HARJ/SRAVN_K11")  # как в `VERSIYA.json` пакета
SRAVN_REL = "docs/plany/harj/SRAVN_K11"  # путь выхода — относительный от корня: README рядов называет каталог выхода как задан (так собран пакет)


def test_check_passes_and_writes_nothing_base(capsys):
    """Блок 11: `--check` базовой K14.W62 (`i2_b11.check`, пересборка по готовым рядам) — код 0, «check: ок», ничего не пишет (раньше проверялась сборка K11.Jl15 против `ITOG2/`)."""
    before = snapshot()
    assert B.check() == 0
    assert "check: ок" in capsys.readouterr().out
    assert snapshot() == before


def test_check_passes_and_writes_nothing_k11_comparison_package(capsys, monkeypatch):
    """K11.Jl15 — строка сравнения: её пакет `SRAVN_K11/` сверяется той же командой `--versiya … --check` (код 0, ничего не пишет)."""
    monkeypatch.chdir(S.ROOT)
    before = snapshot() | {k: v for k, v in snapshot_dir(S.ROOT / SRAVN_REL).items()}
    assert VR.check(B.OLD, ROWS_REL, Path(SRAVN_REL)) == 0
    assert "check: ок" in capsys.readouterr().out
    assert snapshot() | snapshot_dir(S.ROOT / SRAVN_REL) == before


def test_check_base_catches_changed_file_and_k11_package_tamper(tmp_path, capsys, monkeypatch):
    """Мутант (расхождение ловится): один лишний байт в таблице пакета K11.Jl15 — `check` даёт код 1 (копия пакета, оригинал не трогается)."""
    monkeypatch.chdir(tmp_path)
    shutil.copytree(S.ROOT / SRAVN_REL, tmp_path / "pk")
    p = tmp_path / "pk" / "PERIOD_CHISLA.csv"
    p.write_bytes(p.read_bytes() + b" ")
    assert VR.check(B.OLD, B.DATA[B.OLD], Path("pk")) == 1 and "PERIOD_CHISLA.csv" in capsys.readouterr().out


def test_check_catches_changed_table_and_failed_control(built, capsys):
    bad = {**built, "files": {**built["files"], "SVOD.csv": built["files"]["SVOD.csv"] + "x\n"}}
    assert V.check(lambda: bad) == 1 and "SVOD.csv не равен пересборке" in capsys.readouterr().out
    bad2 = {**built, "kontrol": {**built["kontrol"], "ok": False}}
    assert V.check(lambda: bad2) == 1 and "контроль воспроизведения" in capsys.readouterr().out


def test_control_matches_pod_k11(built):
    k = built["kontrol"]
    assert k["ok"] and len(k["ряды"]) == 9 and all(v["max_отн_расхождение"] <= S.TOL for v in k["ряды"].values())
    assert k["числа"]["D"]["ok"] and abs(k["числа"]["D"]["расчёт"] - S.dist({h: k["числа"][f"full.h{h}"]["расчёт"] for h in S.HORIZONS}, {h: k["числа"][f"test.h{h}"]["расчёт"] for h in S.HORIZONS})) < 1e-12


def test_unknown_flag_refused(capsys):
    before = snapshot()
    assert K.main(["--freeze"]) == 2 and K.main([]) == 2 and K.main(["--out", "--check"]) == 2
    assert snapshot() == before
