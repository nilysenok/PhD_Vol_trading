"""R14, HAR-J h5: простая и рекомендованная `UPR11.HJ5.S1`; `UPR11.HJ5.C1` — отдельная строка «минимальная, коэффициенты фиксированы»; мутанты: ворота S1 по full, роли."""
from models_v2.gl3v.common import fix_h, fix_h_s14 as S14, fix_h_ver as V

S1, C1 = "UPR11.HJ5.S1", "UPR11.HJ5.C1"


def _plan(monkeypatch, status="воспроизведено"):
    rows = V.read_registry() + [(S1, status, status, "t")]
    monkeypatch.setattr(V, "read_registry", lambda path=V.REGISTRY: rows)
    return fix_h.plan(5)


def _t1(pl):
    return {v["series_id"]: v for v in pl["teams"]["T1"]["versions"]}


def test_s1_simple_recommended_c1_minimal_row(monkeypatch):
    vs = _t1(_plan(monkeypatch))
    assert (vs[S1]["role"], vs[S1]["recommended"]) == ("simple", True)
    assert vs[C1]["role"] == "extra:минимальная, коэффициенты фиксированы" and vs[C1]["recommended"] is False
    assert sum(v["recommended"] for v in vs.values() if v["model"] == "HAR-J") == 1
    fbw = vs[S1]["files_by_window"]
    assert [[f.rsplit("/", 1)[1] for f in g] for g in fbw["dev"]] == [[f"{S1}.dev.parquet"]]
    assert [[f.rsplit("/", 1)[1] for f in g] for g in fbw["full"]] == [[f"{S1}.full.parquet"]]


def test_s1_full_gate_reads_file_and_mutants(tmp_path):
    (tmp_path / "UPR11").mkdir()
    p = tmp_path / S14.S1_FULL
    p.write_text(f"`{S1}`: М17 full 0.6324 при цели 0.74 — ворота (2) пройдены", encoding="utf-8")
    assert S14.s1_full_ok(tmp_path)
    for bad in (f"`{S1}`: М17 full 0.8000 при цели 0.74 — ворота (2) пройдены",
                f"`{S1}`: М17 full 0.6324 при цели 0.74 — ворота (2) не пройдены", ""):
        p.write_text(bad, encoding="utf-8")
        assert not S14.s1_full_ok(tmp_path)
    p.unlink()
    assert not S14.s1_full_ok(tmp_path)


def test_unreproduced_s1_blocks(monkeypatch):
    assert fix_h.blockers(_plan(monkeypatch, "не воспроизведено"))
