"""Р9-K1Sb: проверка K1s берёт базы из выпуска FIX, под которым записаны справочные ряды, а не из живого манифеста (класс № 178/215)."""
import hashlib

from models_v2.gl3v.stat import series as S
from models_v2.gl3v.t4c9 import repfix9 as RF
from models_v2.gl3v.t4k1s import chk, io as IO


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _exact_ids(snap, h, model="HAR-J"):
    with S.use_snapshot(snap):
        return sorted(v["series_id"] for v in S.fix_versions(h) if v["model"] == model and v["role"] == "exact")


def test_h22_release_is_found_by_ref_series_and_differs_from_live_after_role_change():
    old = IO.load_dev(22)
    snap = chk.release_snapshot(22, old["refs"], old["key"])
    live = RF.snapshot_of(RF.live_paths())
    assert snap is not None
    assert snap["22"]["manifest_sha256"] != live["22"]["manifest_sha256"]           # живой переиздан
    assert _exact_ids(snap, 22) != _exact_ids(live, 22)                               # точная HAR-J h22 сменилась (R12: N1)
    assert snap["22"]["manifest_sha256"] in {_sha(RF.archive_paths(r)[22]) for r in RF.archive_revs()}
    assert chk.check_dev(22) == []


def test_mutant_check_reads_live_manifest_is_caught(monkeypatch):
    """Мутант: снимок выпуска заменён живым манифестом после смены точной — проверка обязана краснеть."""
    live = RF.snapshot_of(RF.live_paths())
    monkeypatch.setattr(chk, "release_snapshot", lambda *a, **k: live)
    bad = chk.check_dev(22)
    assert bad and any("X.HARJ" in b or "результат реестра" in b for b in bad)


def test_unknown_release_returns_none_not_live(monkeypatch):
    """Ряды баз не совпали ни с одним выпуском — None (красный), а не молчаливый живой манифест."""
    old = IO.load_dev(22)
    refs = {n: dict(r, lnf0=[x + 1.0 for x in r["lnf0"]]) for n, r in old["refs"].items()}
    assert chk.release_snapshot(22, refs, old["key"]) is None
