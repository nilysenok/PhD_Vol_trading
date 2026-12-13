"""Р7-POW: CLI `--write`/`--check` — отказ на неизвестном аргументе, `--check` не пишет, входы привязаны к записи, CSV сходится с MD."""
import csv
import hashlib
import io
import json

import pytest

from models_v2.gl3v.pow import mdezap as report


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_unknown_argument_refused_before_anything(capsys):
    assert report.main(["--bad"]) == 2 and report.main([]) == 2 and report.main(["--write", "--check"]) == 2
    assert "usage" in capsys.readouterr().err


@pytest.fixture(scope="module")
def built():
    rec = report.parse_record(report.MD.read_text(encoding="utf-8"))
    return report.build(rec) + (rec,)


def test_check_matches_files_and_writes_nothing(built):
    before = (_sha(report.CSV), _sha(report.MD))
    assert report.main(["--check"]) == 0
    assert (_sha(report.CSV), _sha(report.MD)) == before


def test_csv_structure(built):
    rows = list(csv.DictReader(io.StringIO(built[0])))
    mde = [r for r in rows if r["section"] == "mde"]
    assert len(mde) == 9 and {(r["h"], r["family"]) for r in mde} == {(h, f) for h in "1 5 22".split() for f in ("hyb", "lgb", "xgb")}
    for r in mde:
        assert all(r[k] != "" for k in ("T", "lag", "se_pct", "sd_pct", "mde50_pct", "mde80_pct", "n_eff", "share_2020_pct", "pw_1"))
        assert float(r["mde80_pct"]) > float(r["mde50_pct"]) > 0
    itog = [r for r in rows if r["section"] == "itog"]
    st = [r for r in rows if r["section"] == "stupen"]
    assert [r["h"] for r in itog] == ["1", "5", "22"]
    for r in itog:
        mine = [s for s in st if s["h"] == r["h"]]
        assert int(r["n_stages"]) == len(mine) and int(r["n_numeric"]) + int(r["n_none"]) == len(mine)
        assert int(r["n_below_mid"]) == sum(s["below_mid"] == "да" for s in mine)


def test_md_carries_three_verdicts_and_record(built):
    md = built[1]
    assert sum(1 for ln in md.splitlines() if ln.startswith("**h")) == 3
    assert report.parse_record(md)["inputs_sha256"] == built[2]["inputs_sha256"]


def test_mutation_changed_input_is_refused(built):
    rec = dict(built[2], inputs_sha256="0" * 64)
    with pytest.raises(SystemExit):
        report.build(rec)


def test_record_without_block_refused():
    with pytest.raises(SystemExit):
        report.parse_record("# нет записи")


def test_record_is_json(built):
    assert set(json.loads(json.dumps(built[2]))) >= {"code_sha256", "inputs_sha256", "time", "n_inputs"}
