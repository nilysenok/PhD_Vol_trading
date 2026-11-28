"""Лист Р5-XGB: генератор по снимку входов — `--check` зелёный и ничего не пишет, неизвестный флаг отказывает, мутации ловятся."""
import hashlib

from models_v2.gl3v.t2ust import build, inputs as I, tables as T


def _digest() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(I.OUT.iterdir()) if p.is_file()}


def test_check_is_green_and_writes_nothing():
    before = _digest()
    assert build.main(["--check"]) == 0
    assert _digest() == before


def test_unknown_flag_refuses_without_write():
    before = _digest()
    for arg in ("--help", "--chek", ""):
        assert build.main([arg]) == 2
    assert build.main([]) == 2 and _digest() == before


def test_mutation_hydr_replaced_is_caught_by_check(monkeypatch):
    monkeypatch.setattr(T, "HYDR", "VTBR")
    assert build.main(["--check"]) == 1


def test_mutation_tampered_series_sha_is_caught(monkeypatch):
    snap = I.load_snapshot()
    k = sorted(snap["series_sha"])[0]
    snap["series_sha"][k] = "0" * 64
    assert any(k in m for m in I.verify_snapshot(snap))


def test_fix_numbers_reproduced_and_h22_figures():
    snap = I.load_snapshot()
    from models_v2.gl3v.stat import series as S
    with S.use_snapshot(snap["fix"]):
        for h in I.HS:
            tick = T.tick_rows(h, T.own(T.load(h)))
            ck = T.fixcheck_rows(h, tick, snap)
            assert (ck["diff_full"].abs() < 5e-5).all() and (ck["diff_dev"].abs() < 5e-5).all()
    x = ck[ck["model"] == "xgb"].iloc[0]
    assert abs(x["m17_full"] - 1.0750) < 5e-5  # h22: М17 full XGBoost
