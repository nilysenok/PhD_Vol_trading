"""TA-CORE: CLI-проверки только читают и идут боевым путём (гейты C.G1–C.G4; TA-M10, TA-M14, № 123, № 182 в).
`ta_core_chk.main` не меняет ни одного файла (независимый снимок sha256 до/после); проверка вызывает `ta_core.series` — подмена `series` портит её результат."""
import importlib

import numpy as np
import pytest

import test_s18_ta_core_h as H

FLAGS = ("--check-nest", "--check-known", "--check-inputs", "--check-pit")
FAST = FLAGS[:3]


def chk():
    H.mod()  # мутант (TA_CORE_PATH) подключается до импорта проверок
    return importlib.import_module("models_v2.s18.ta_core_chk")


def run_cli(flag):
    try:
        rc = chk().main([flag])
    except SystemExit as e:
        rc = e.code
    return 0 if rc in (None, 0) else rc


@pytest.mark.parametrize("flag", FLAGS)
def test_check_passes_and_changes_no_file_ta_m10(flag):
    """TA-M10: независимый снимок (data/regen/harj_struct, docs/otchety/harj_struct, harj_x1 [+ каталог мутанта]) до и после равен."""
    before = H.snapshot()
    assert run_cli(flag) == 0
    assert H.snapshot() == before


def test_snapshot_detector_sees_write_create_and_mtime_touch(tmp_path):
    """Без этого TA-M10 неразличим (№ 184): запись в TA/ и CHECKPOINT (аналоги в tmp), создание файла и касание mtime меняют снимок."""
    ta, ck = tmp_path / "TA", tmp_path / "CHECKPOINT.json"
    ta.mkdir()
    ck.write_text("{}")
    items = [ta, ck, tmp_path / "ALL_TRIALS.csv"]
    s0 = H.snapshot(items)
    (ta / "ta.parquet").write_text("1")
    s1 = H.snapshot(items)
    ck.write_text("{}")  # то же содержимое, другой mtime
    s2 = H.snapshot(items)
    (tmp_path / "ALL_TRIALS.csv").write_text("x")
    s3 = H.snapshot(items)
    assert len({s0, s1, s2, s3}) == 4
    assert "harj_struct/TA" in str(H.watch()[0]) and any(p.name == "CHECKPOINT.json" for p in H.watch())


def test_cli_own_state_detector_fails_when_check_writes_ta_m10(monkeypatch, tmp_path):
    """Собственный контроль `ta_core_chk.state()`: проверка, пишущая выход TA/ или S_TA_*, даёт код 1."""
    c, m = chk(), H.mod()
    (tmp_path / "data/regen/harj_struct/TA").mkdir(parents=True)
    (tmp_path / "docs/otchety/harj_struct").mkdir(parents=True)
    monkeypatch.setattr(c, "ROOT", tmp_path)
    real, done = m.series, []

    def writing(kind, rv, *a, **k):
        if not done:
            done.append(1)
            (tmp_path / "data/regen/harj_struct/TA/ta.parquet").write_bytes(b"x")
        return real(kind, rv, *a, **k)
    monkeypatch.setattr(m, "series", writing)
    assert run_cli("--check-known") != 0


@pytest.mark.parametrize("flag", FAST + ("--check-pit",))
def test_check_goes_through_series_and_fails_when_series_is_spoiled_ta_m14(monkeypatch, flag):
    """TA-M14: подмена `ta_core.series` (π + 1e-9) роняет проверку; проверка мимо `series` (напр. через `recurse`) осталась бы зелёной."""
    m = H.mod()
    real, calls = m.series, []

    def spoiled(kind, rv, *a, **k):
        calls.append(kind)
        out = dict(real(kind, rv, *a, **k))
        out["pi"] = np.asarray(out["pi"], float) + 1e-9
        return out
    monkeypatch.setattr(m, "series", spoiled)
    assert run_cli(flag) != 0
    assert calls, flag


def test_pit_check_calls_series_for_all_five_kinds(monkeypatch):
    m = H.mod()
    real, seen = m.series, set()

    def spy(kind, *a, **k):
        seen.add(kind)
        return real(kind, *a, **k)
    monkeypatch.setattr(m, "series", spy)
    assert run_cli("--check-pit") == 0
    assert seen == set(H.KINDS)


def test_nest_check_never_runs_ta_tac_tax_tap_with_real_activity_on_real_rv(monkeypatch):
    """C.G1: S-TA, S-TAC, S-TAX, S-TAP с реальной активностью на реальной RV не вызываются; TA — только при a := 1."""
    m = H.mod()
    real, seen = m.series, []
    rv_real = H.rck()["rv"].to_numpy(float)

    def spy(kind, rv, *a, **k):
        inp = k.get("inp", a[2] if len(a) > 2 else None)
        seen.append((kind, np.array_equal(np.asarray(rv, float), rv_real), inp))
        return real(kind, rv, *a, **k)
    monkeypatch.setattr(m, "series", spy)
    assert run_cli("--check-nest") == 0
    on_real = [(kind, inp) for kind, is_real, inp in seen if is_real]
    assert any(kind == "TA1" for kind, _ in on_real)
    for kind, inp in on_real:
        assert kind in ("TA1", "TA") and (kind == "TA1" or np.all(np.asarray(inp["a"], float) == 1.0)), kind
