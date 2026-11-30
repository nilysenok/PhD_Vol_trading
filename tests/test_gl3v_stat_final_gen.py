"""Р4-DMF: генератор `stat.final` — `--write`/`--check`, снимок входов (класс № 178), отказ на неизвестном флаге, Холм по объявленным семействам в готовых файлах."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import gl3v_fixt8_lib as L8
import pandas as pd
from gl3v_fixt7_indep import m17_of

from models_v2.gl3v.common import reestr
from models_v2.gl3v.stat import final, final_stat as FS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/otchety/gl3v/STAT"
FILES = ["FINAL_ZH1.csv", "FINAL_ZH2.csv", "FINAL_ZH3.csv", "FINAL_ZH4.csv", "FINAL_ZH5.csv", "FINAL_ZH6.csv", "FINAL_H18.csv", "FINAL.md"]


def mtimes():
    return {n: (OUT / n).stat().st_mtime_ns for n in FILES + ["INPUTS/final_FIX.json"]}


def test_unknown_flag_refuses_without_write_or_calculation():
    before = mtimes()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.stat.final", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and mtimes() == before


def test_check_is_green_writes_nothing_and_does_not_read_live_registry(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("--check читает живой реестр")
    monkeypatch.setattr(reestr, "n_program", boom)  # класс № 178: N реестра — из снимка
    before = mtimes()
    assert final.main(["--check"]) == 0 and mtimes() == before
    assert "OK" in capsys.readouterr().out


def test_tampered_snapshot_input_sha_makes_check_red(monkeypatch, tmp_path, capsys):
    shot = json.loads(final.SNAP.read_text(encoding="utf-8"))
    key = next(iter(shot["extra"]["files"]))
    shot["extra"]["files"][key] = "0" * 64  # вход изменился после --write
    p = tmp_path / "snap.json"
    p.write_text(json.dumps(shot), encoding="utf-8")
    monkeypatch.setattr(final, "SNAP", p)
    assert final.main(["--check"]) == 1 and "изменились" in capsys.readouterr().out
    monkeypatch.setattr(final, "SNAP", tmp_path / "нет.json")
    assert final.main(["--check"]) == 1 and "нужен `--write`" in capsys.readouterr().out


def test_tampered_n_registry_in_snapshot_is_reflected_so_check_is_red(monkeypatch, tmp_path):
    shot = json.loads(final.SNAP.read_text(encoding="utf-8"))
    shot["extra"]["n_registry"] += 1  # N реестра берётся из снимка: подмена снимка краснит
    p = tmp_path / "snap.json"
    p.write_text(json.dumps(shot), encoding="utf-8")
    monkeypatch.setattr(final, "SNAP", p)
    assert final.main(["--check"]) == 1


def test_written_holm_uses_declared_m_per_family_and_window():
    with open(OUT / "FINAL_ZH4.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    # семейство `reserve` (справочная строка «против резерва») пишется, только если у блока гибрида есть `frame.ref` (R8: h5; R9, (125) Б3: ни у одного канала — строк нет, генератор не падает)
    has_ref = any("ref" in (L8.hybrid(h) or {}).get("frame", {}) for h in (1, 5, 22))
    written = {fam: [r for r in rows if r["family"] == fam and r["window"] == "full"] for fam in FS.FAMILIES}
    assert {fam for fam, g in written.items() if not g} == (set() if has_ref else {"reserve"})
    for fam, m in FS.FAMILIES.items():
        g = written[fam]
        if not g:
            continue
        assert all(int(r["m_declared"]) == m for r in g)
        g.sort(key=lambda r: int(r["rank"]))
        p = [float(r["p1"]) for r in g]
        assert p == sorted(p)  # ранги по возрастанию p
        run = 0.0
        for i, r in enumerate(g):  # Холм «вручную»: max_{j ≤ i} min(1, (m − j)·p_j)
            run = max(run, min(1.0, (m - i) * p[i]))
            assert abs(float(r["p_holm"]) - run) < 1e-9, (fam, i)
    assert {r["family"] for r in rows} == set(FS.FAMILIES) - {fam for fam, g in written.items() if not g}


def test_h1_main_family_has_nine_rows_per_window_and_hybrid_h1_is_t4c4k():
    with open(OUT / "FINAL_ZH1.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["window"] == "full"]
    assert len(rows) == 9 and {(r["hyp"], r["h"]) for r in rows} == {(h, k) for h in ("H1.4", "H1.5", "H1.6") for k in ("1", "5", "22")}
    b1 = L8.hybrid(1)  # Р7-T8: канал h1 — блок манифеста (R8); без блока (R7) — ряд цикла 4 T4C4K
    if b1 is None:
        assert all("T4C4K" in r["hybrid"] for r in rows if r["h"] == "1") and all(abs(float(r["m17_new"]) - m17_of(pd.read_parquet(L8.ROOT / "data/regen/gl3v/T4/T4C4K.full_h1.parquet"), "f_F", "full")) < 1e-4 for r in rows if r["h"] == "1" and r["hyp"] == "H1.4")
    else:
        assert b1["id"].split(".")[-1] in " ".join(r["hybrid"] for r in rows if r["h"] == "1") and all(abs(float(r["m17_new"]) - b1["numbers"]["m17_full"]) < 1e-4 for r in rows if r["h"] == "1" and r["hyp"] == "H1.4")
