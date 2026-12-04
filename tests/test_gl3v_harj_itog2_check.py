"""HARJ-ITOG2: `--check` ничего не пишет и проходит на собранном итоге; расхождение в файле ловится (код возврата 1); неизвестный флаг — отказ без записи."""
from __future__ import annotations

import pytest

from models_v2.gl3v.harj_itog2 import i2_komanda as K, i2_spec as S, i2_vyhody as V

pytestmark = pytest.mark.skipif(not (S.DOCS / "ITOG.md").exists(), reason="итог ещё не собран (`--out`)")


def snapshot() -> dict:
    roots = (S.DOCS, S.OUT)
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for r in roots for p in sorted(r.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def built():
    return V.build()


def test_check_passes_and_writes_nothing(built, capsys):
    before = snapshot()
    assert V.check(lambda: built) == 0
    assert "check: ок" in capsys.readouterr().out
    assert snapshot() == before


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
