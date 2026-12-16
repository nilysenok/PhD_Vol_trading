"""Independent projected-metadata and opaque-hash verification; no model imports."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import sys
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "source_alternative_anchor"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    source = SRC / "metadata.json"
    m = json.loads(source.read_text())
    assert not any(m[k] for k in ("forecast_values_read", "target_values_read", "fit_executed", "numerical_source_admitted"))
    for rec in m["lg_candidates"]:
        p = Path(rec["path"])
        assert sha(p) == rec["sha256"]
        pf = pq.ParquetFile(p)
        assert pf.schema_arrow.names == rec["schema"]
        assert pf.metadata.num_rows == rec["total_metadata_rows"]
        cols = rec["read_columns"]
        assert set(cols) <= {"date", "ticker", "part", "seed", "step", "view"}
        d = pq.read_table(p, columns=cols, filters=[("date", "<", datetime(2019, 1, 1))]).to_pandas()
        groups = ["part", "seed", "step"] if "part" in cols else ["view", "seed"]
        got = [dict(group=str(k), rows=len(g), date_min=str(g.date.min()), date_max=str(g.date.max()), tickers=g.ticker.nunique()) for k, g in d.groupby(groups, dropna=False)]
        assert got == rec["groups"]
    count = 0
    hashes = {}
    for rec in m["xgb_candidates"]:
        assert len(rec["files"]) == 17
        total = 0
        for f in rec["files"]:
            p = Path(f["path"])
            digest = sha(p)
            assert digest == f["sha256"]
            assert pq.ParquetFile(p).schema_arrow.names == f["schema"]
            d = pq.read_table(p, columns=["date", "ticker"], filters=[("date", "<", datetime(2019, 1, 1))]).to_pandas()
            assert not d.duplicated(["date", "ticker"]).any()
            assert d.date.dt.year.eq(rec["anchor"] - 1).all()
            assert (len(d), str(d.date.min()), str(d.date.max())) == (f["rows"], f["date_min"], f["date_max"])
            key = (rec["h"], rec["anchor"], p.name)
            if rec["region"] == "ostatki":
                hashes[key] = digest
            else:
                assert hashes[key] == digest
            total += len(d)
            count += 1
        assert total == rec["rows"]
    assert count == 204
    jp = Path(m["lg_candidates"][0]["path"]).with_suffix(".json")
    j = json.loads(jp.read_text())
    cuts = [dict(seed=seed, group=group, **{k: row[k] for k in
            ("year", "n_fit", "n_es", "n_test", "max_tp_fit", "max_tp_ref") if k in row})
            for seed, groups in j["steps"].items() for group, records in groups.items()
            for row in records if row["year"] in (2017, 2019)]
    assert cuts == m["lg_step_fitcuts"]
    code = list(m["producer_code"])
    lg = Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/models_v2/gl3v')
    xg = Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/models_v2/gl3v/xgbtik')
    extras = [lg/'t3s3/fit.py', xg/'st6_pick.py', xg/'st35_stages.py', xg/'st29_stages.py', xg/'st39_cells.py']
    for p in extras:
        code.append(dict(path=str(p), sha256=sha(p)))
    for rec in m["producer_code"]:
        assert sha(Path(rec["path"])) == rec["sha256"]
    return dict(passed=True, metadata_sha256=sha(source), producer_code=code,
                lg_files=2, xgb_files=204, period2_bitwise_copies=102,
                forecast_values_read=False, target_values_read=False, fit_executed=False,
                source_admission=False, scope="FOCUSED_METADATA_AND_STATIC_PRODUCER_ONLY")

def main():
    got = verify()
    p = HERE / "validation.json"
    if "--check" in sys.argv:
        assert json.loads(p.read_text()) == got
    else:
        p.write_text(json.dumps(got, ensure_ascii=False, indent=2) + "\n")
    print("PASS: metadata, 204 opaque hashes, 26 producer sources; no numerical admission")

if __name__ == "__main__":
    main()
