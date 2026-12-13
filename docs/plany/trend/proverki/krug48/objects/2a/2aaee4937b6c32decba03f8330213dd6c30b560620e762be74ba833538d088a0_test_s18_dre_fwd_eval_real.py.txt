"""Тестировщик dre_fwd_eval: реальный журнал и архив (только чтение), CLI --show / --write / --check, снимки (класс № 204 г: сверка со снимком ДО тестов).
Записи — только в tmp (`--out`)."""
import json
import shutil

import pandas as pd
import pytest
import s18_dre_fwd_eval_helpers as H
from models_v2 import daily as D
from models_v2.s19.dre2_src import R2_END, Src2

E, V = H.E, H.V


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.snap(*H.GUARDED)
    yield
    assert H.snap(*H.GUARDED) == before, "боевые data/dre_fwd, data/fwd2 или DRE изменены тестами"


@pytest.fixture(scope="module")
def real():
    src = Src2()
    return {"src": src, "res": E.evaluate(E.JOURNAL.read_bytes(), src), "rck": pd.read_parquet(E.RCK, columns=["d", "t_plus", "rv"]).tail(10)}


def test_real_journal_8_retro_0_prospective_target_open(real):
    r = real["res"]
    assert r["bad"] == [] and r["refused"] == []
    assert len(r["pairs"]) == 8 and {p["status"] for p in r["pairs"]} == {V.ST_R}
    assert [p["t_plus"] for p in r["pairs"]] == ["2026-11-11", "2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20"]
    assert [(o["d"], o["t_plus"], o["status"]) for o in r["open_"]] == [("2026-11-20", "2026-11-23", V.ST_P)]
    assert all(p["rv_check"] == "цепочка+независимо" for p in r["pairs"])


def test_rv_definition_equals_rck_bitwise_on_archive_pairs(real):
    chain = E.rv_chain(real["src"], R2_END)
    for _, x in real["rck"].iterrows():
        d, t, rv = pd.Timestamp(x["d"]), pd.Timestamp(x["t_plus"]), float(x["rv"])
        assert chain[d] == (t, rv)
        assert E.rv_indep(real["src"], d, t) == rv


def test_window_mutants_differ_from_rck(real, monkeypatch):
    rows = [(pd.Timestamp(x["d"]), pd.Timestamp(x["t_plus"]), float(x["rv"])) for _, x in real["rck"].iterrows()]
    # Src2.bars уже обрезает сессию на 18:40 (проверено: макс. begin 18:40, мин. 06:50), поэтому верхняя граница независимого пути на реальных данных
    # ненаблюдаема — её ловит синтетика (test_s18_dre_fwd_eval_syn); нижняя 10:00 наблюдаема.
    M = H.mutant("win_1850_real", ("mn <= 18 * 60 + 40", "mn <= 18 * 60 + 50"))
    assert all(M.rv_indep(real["src"], d, t) == rv for d, t, rv in rows)
    for name, old, new in (("win_low590_real", "(mn >= 600)", "(mn >= 590)"), ("win_nolow_real", "(mn >= 600) & ", "")):
        M = H.mutant(name, (old, new))
        assert sum(M.rv_indep(real["src"], d, t) != rv for d, t, rv in rows) >= 5, name
    monkeypatch.setattr(D, "T_TO", "18:50")
    ch = E.rv_chain(real["src"], R2_END)
    assert sum(ch[d][1] != rv for d, t, rv in rows) >= 1


def test_unclosed_target_is_not_in_table_and_mutant_closes_it(real):
    assert E.closed(real["src"], pd.Timestamp("2026-11-23"))[0] is False
    assert "2026-11-23" not in [p["t_plus"] for p in real["res"]["pairs"]]
    M = H.mutant("closed_real", ('if not (b["begin"] == t + pd.Timedelta(hours=18, minutes=40)).any():', "if False:"), ("if miss:", "if False:"))
    assert M.closed(real["src"], pd.Timestamp("2026-11-23"))[0] is True  # мутант без обеих проверок закрывает цель; честный модуль — нет


def run_cli(capsys, *argv):
    rc = E.main(list(argv))
    return rc, capsys.readouterr().out


def test_show_reads_only_and_shows_retro(capsys, tmp_path):
    before = H.snap(*H.GUARDED, tmp_path)
    rc, out = run_cli(capsys, "--show")
    assert rc == 0 and H.snap(*H.GUARDED, tmp_path) == before
    assert out.count("| retro |") == 8 and "| prospective |" not in out
    assert "### retro\nзакрытых пар: 8" in out and "### prospective\nнет закрытых пар" in out
    assert "не закрыта: d 2026-11-20 → t⁺ 2026-11-23 (prospective)" in out and "РАСХОЖДЕНИЕ" not in out
    rc, out2 = run_cli(capsys, "--show", "--out", str(tmp_path))
    assert rc == 0 and list(tmp_path.iterdir()) == [] and out2 == out


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    out = tmp_path_factory.mktemp("evt_out")
    assert E.main(["--write", "--out", str(out)]) == 0
    return out


def test_write_files_header_and_numbers_from_table(written):
    hdr, rows, _ = E.parse_csv((written / "FWD_EVAL.csv").read_text(encoding="utf-8"))
    for k in ("v", "статус", "written_at", "code_sha256", "journal_sha256", "journal_bytes", "journal_rows", "manifest_sha256", "manifest_bytes", "n_pairs"):
        assert k in hdr
    assert hdr["n_pairs"] == "8" and len(rows) == 8 and hdr["journal_sha256"] == E.IO.sha_file(E.JOURNAL) and hdr["journal_rows"] == "9"
    md = (written / "FWD_EVAL.md").read_text(encoding="utf-8")
    for r in rows:
        line = next(x for x in md.splitlines() if x.startswith("| %s | %s |" % (r["d"], r["t_plus"])))
        assert all(E.f4(r[c]) in line for c in ("rv", "l_DRe", "l_W9", "d1", "d2", "dk2", "dk3")), line
    assert "p-знач" not in md.split("## Пары")[1].lower()


def test_second_write_is_noop_and_changed_journal_adds_version(written, tmp_path, monkeypatch, capsys):
    out = tmp_path / "o"
    shutil.copytree(written, out)
    old = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()}
    rc, txt = run_cli(capsys, "--write", "--out", str(out))
    assert rc == 0 and "noop" in txt and {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()} == old
    lines = E.JOURNAL.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["F"]["DRe"] *= 1.5
    j = tmp_path / "j.jsonl"
    j.write_text("\n".join([json.dumps(row)] + lines[1:]) + "\n", encoding="utf-8")
    monkeypatch.setattr(E, "JOURNAL", j)
    rc, txt = run_cli(capsys, "--write", "--out", str(out))
    assert rc == 0 and "written" in txt
    assert all((out / n).read_bytes() == b for n, (b, _) in old.items()) and len(list(out.iterdir())) == 4


def test_check_reads_only_ok_and_new_lines_noted(written, tmp_path, monkeypatch, capsys):
    out = tmp_path / "o"
    shutil.copytree(written, out)
    before = H.snap(out)
    rc, txt = run_cli(capsys, "--check", "--out", str(out))
    assert rc == 0 and "ok" in txt and H.snap(out) == before
    j = tmp_path / "j.jsonl"
    j.write_bytes(E.JOURNAL.read_bytes() + (json.dumps(H.nrow("2026-11-23")) + "\n").encode())
    monkeypatch.setattr(E, "JOURNAL", j)
    rc, txt = run_cli(capsys, "--check", "--out", str(out))
    assert rc == 0 and H.snap(out) == before
    assert E.main(["--check", "--out", str(tmp_path / "empty")]) == 1


@pytest.mark.parametrize("what", ["csv_value", "md_number", "journal_prefix", "hdr_sha"])
def test_check_catches_tampering(what, written, tmp_path, monkeypatch, capsys):
    out = tmp_path / "o"
    shutil.copytree(written, out)
    csv, md = out / "FWD_EVAL.csv", out / "FWD_EVAL.md"
    _, rows, _ = E.parse_csv(csv.read_text(encoding="utf-8"))
    if what == "csv_value":
        csv.write_text(csv.read_text(encoding="utf-8").replace(repr(rows[0]["l_DRe"]), repr(rows[0]["l_DRe"] * 1.01), 1), encoding="utf-8")
    elif what == "md_number":
        md.write_text(md.read_text(encoding="utf-8").replace(E.f4(rows[0]["rv"]), "9.9999", 1), encoding="utf-8")
    elif what == "hdr_sha":
        csv.write_text(csv.read_text(encoding="utf-8").replace("journal_sha256: ", "journal_sha256: 0", 1), encoding="utf-8")
    else:
        lines = E.JOURNAL.read_text(encoding="utf-8").splitlines()
        j = tmp_path / "j.jsonl"
        j.write_text(lines[0].replace("retro", "retrx", 1) + "\n" + "\n".join(lines[1:]) + "\n", encoding="utf-8")
        monkeypatch.setattr(E, "JOURNAL", j)
    rc, txt = run_cli(capsys, "--check", "--out", str(out))
    assert rc == 1 and "FAIL" in txt, txt
