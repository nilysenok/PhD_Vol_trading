"""Р5-SIMPLGB: отчёты пересобираются из рядов и решений; подменённое число ловится; full считался только принятым; сложность сверяется со снимком."""
from __future__ import annotations

import shutil

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3s2 import chain, measure, report, spec as S


def test_check_passes_on_real_files_and_catches_substituted_number(tmp_path, monkeypatch):
    assert report.main(["--check", "dev"]) == 0 and report.main(["--check", "full"]) == 0
    for w in ("dev", "full"):
        p = tmp_path / f"{w}.md"
        shutil.copy(report.PATH[w], p)
        txt = p.read_text()
        i = txt.index("0.3742")
        p.write_text(txt[:i] + "0.3743" + txt[i + 6:])
        monkeypatch.setitem(report.PATH, w, p)
        assert report.main(["--check", w]) == 1, "подменённое число не поймано"


def test_unknown_flag_refuses_without_write(tmp_path, monkeypatch):
    before = {p: p.read_bytes() for p in report.PATH.values()}
    assert report.main(["--help"]) == 2 and report.main(["--chek", "dev"]) == 2
    assert {p: p.read_bytes() for p in report.PATH.values()} == before


def test_full_only_for_accepted_and_registered_after_decision():
    dec = {r["id"]: r for r in chain.load()}
    reg = {r["id"]: r["time"] for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith("T3S2.") and r["id"].endswith(".full")}
    for k in (c[0] for c in S.CHAIN):
        has_file = k != "KL0" and any(p.exists() for p in S.paths(k, "full"))
        acc = k in dec and dec[k]["accepted"] and k != "KL0"
        assert has_file == (acc and f"T3S2.{k}.full" in reg) and (acc or not has_file), k
        if f"T3S2.{k}.full" in reg:
            assert reg[f"T3S2.{k}.full"] >= dec[k]["time"]


def test_complexity_snapshot_matches_series_deterministic_fields():
    assert measure.check() == 0
    assert S.CARD.read_text().count("T3S2.") >= 11
