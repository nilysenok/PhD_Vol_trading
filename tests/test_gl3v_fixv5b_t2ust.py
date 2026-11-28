"""Р5-FIXV2 (класс в, № 178): закрытая проверка t2ust читает копию NI_FIX из снимка входов, а не живой `STAT/NI_FIX.csv`."""
import hashlib

from models_v2.gl3v.t2ust import build, inputs as I


def test_check_does_not_depend_on_live_ni_fix(tmp_path, monkeypatch):
    """Живой NI_FIX переписан другой командой (переиздание FIX) — закрытый этап остаётся зелёным."""
    other = tmp_path / "NI_FIX.csv"
    other.write_text(I.NI_FIX.read_text(encoding="utf-8").replace("T2U.Kv.r2", "T2S2.D1"), encoding="utf-8")
    monkeypatch.setattr(I, "NI_FIX", other)
    assert build.main(["--check"]) == 0


def test_snapshot_copy_matches_recorded_sha():
    snap = I.load_snapshot()
    assert I.NI_COPY.exists() and hashlib.sha256(I.NI_COPY.read_bytes()).hexdigest() == snap["ni_fix_sha"]


def test_mutation_tampered_copy_is_caught(tmp_path, monkeypatch):
    bad = tmp_path / "copy.csv"
    bad.write_text(I.NI_COPY.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    monkeypatch.setattr(I, "NI_COPY", bad)
    assert any("NI_FIX" in m for m in I.verify_snapshot(I.load_snapshot()))
