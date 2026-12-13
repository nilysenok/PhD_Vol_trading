"""Р3-TST4: `fig.kalfig` (рисунок «без калибровки / с калибровкой / цель») и `svod.sections` (разделы сводки Ж-313 п. 14).
Все входы — синтетические файлы в tmp; боевые таблицы и PNG не читаются и не пишутся."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from models_v2.gl3v.fig import kalfig
from models_v2.gl3v.svod import data as sd, ext, sections
from tests.test_gl3v_r4t_util import mutant


def key_of(m: str, h: int) -> str:
    return sd.CURRENT_H.get((m, h), sd.CURRENT[m])


def m17_val(i: int, h: int) -> float:
    return 0.30 + 0.01 * i + 0.001 * h


def write_inputs(tmp: Path, kl0_shift: float = 0.0, drop_kal: tuple | None = None, drop_target: tuple | None = None) -> dict:
    cells = [(m, h) for m in sd.MODELS for h in sd.HS]
    m17 = tmp / "M17_ALL.csv"
    with m17.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "h", "window", "status", "n_rows", "M17", "D1", "loto_max", "loto_max_ticker"])
        for i, (m, h) in enumerate(cells):
            ok = m != "Гибрид"  # у гибрида full нет
            w.writerow([key_of(m, h), h, "full", "ок" if ok else "нет ряда", 1000, m17_val(i, h) if ok else "", m17_val(i, h) if ok else "", 0.9, "AAA"])
    kal = tmp / "KAL_OSN.csv"
    with kal.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(ext.KAL_COLS))
        for i, (m, h) in enumerate(cells):
            if m == "Гибрид" or (m, h) == drop_kal:
                continue
            w.writerow([key_of(m, h), h, "KL1", m17_val(i, h) + kl0_shift, m17_val(i, h) - 0.05])
    ts = tmp / "TSELI.csv"
    with ts.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(sd.HEADS["TSELI"])
        for m, h in cells:
            if (m, h) != drop_target:
                w.writerow([m, h, "тест 2019" if m == "GJR-GARCH" else "full D1", "—" if m == "GJR-GARCH" else "0.480", "синтетика"])
    return {"m17_path": m17, "kal_path": kal, "tseli_path": ts}


def test_rows_known_answer(tmp_path):
    src = write_inputs(tmp_path)
    rs = kalfig.rows(**src)
    assert len(rs) == 21
    r = next(x for x in rs if x["model"] == "HAR-J" and x["h"] == 5)
    i = [(m, h) for m in sd.MODELS for h in sd.HS].index(("HAR-J", 5))
    assert r["series"] == "t1_final" and r["kl"] == "KL1" and r["target"] == 0.48
    assert r["M17_without"] == pytest.approx(m17_val(i, 5)) and r["M17_with"] == pytest.approx(m17_val(i, 5) - 0.05)
    g = next(x for x in rs if x["model"] == "GJR-GARCH" and x["h"] == 1)
    assert g["target"] is None, "цель «—» не число"
    hyb = next(x for x in rs if x["model"] == "Гибрид" and x["h"] == 1)
    assert hyb["M17_without"] is None and hyb["M17_with"] is None and hyb["kl"] is None
    assert next(x for x in rs if x["model"] == "LightGBM" and x["h"] == 22)["series"] == "T3c3.F3"  # CURRENT_H: лучший принятый ряд ячейки


def test_tolerance_between_kal_osn_and_m17_all_is_exactly_ext_tol(tmp_path):
    kalfig.rows(**write_inputs(tmp_path, kl0_shift=ext.TOL_KAL * 0.9))
    d = tmp_path / "b"
    d.mkdir()
    with pytest.raises(kalfig.NoData, match="не равен"):
        kalfig.rows(**write_inputs(d, kl0_shift=ext.TOL_KAL * 1.5))


def test_missing_calibrated_or_target_row_refuses(tmp_path):
    with pytest.raises(kalfig.NoData, match="нет калиброванного"):
        kalfig.rows(**write_inputs(tmp_path, drop_kal=("XGBoost", 5)))
    d = tmp_path / "b"
    d.mkdir()
    with pytest.raises(kalfig.NoData, match="нет строки"):
        kalfig.rows(**write_inputs(d, drop_target=("LSTM", 22)))
    with pytest.raises(kalfig.NoData, match="нет файла"):
        kalfig.rows(m17_path=tmp_path / "нет.csv", kal_path=tmp_path / "KAL_OSN.csv", tseli_path=tmp_path / "TSELI.csv")


def test_write_then_check_green_then_red_after_edit_and_check_writes_nothing(tmp_path):
    src = write_inputs(tmp_path)
    out = tmp_path / "FIG"
    assert kalfig.write(out, **src) == 0 and not list(out.glob("*.tmp"))
    assert kalfig.check(out, **src) == 0
    snap = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()}
    csv_p = out / "fig_kal.csv"
    csv_p.write_text(csv_p.read_text().replace("0.480000", "0.490000", 1))
    edited = csv_p.read_bytes()
    assert kalfig.check(out, **src) == 1
    assert csv_p.read_bytes() == edited and {p.name for p in out.iterdir()} == set(snap), "--check изменил или создал файл"
    png = out / "fig_kal.png"
    png.write_bytes(b"not a png")
    assert any("PNG" in b for b in kalfig.problems(out, **src))


def test_check_red_when_source_number_changes_after_write(tmp_path):
    src = write_inputs(tmp_path)
    out = tmp_path / "FIG"
    kalfig.write(out, **src)
    other = tmp_path / "b"
    other.mkdir()
    s2 = write_inputs(other, kl0_shift=0.0)
    text = s2["kal_path"].read_text().replace("KL1", "KL2", 1)
    s2["kal_path"].write_text(text)
    assert kalfig.check(out, **s2) == 1, "смена выбранной калибровки в источнике должна краснить --check"


def test_mutants_caught_by_known_answer(tmp_path, monkeypatch):
    src = write_inputs(tmp_path)
    base = kalfig.rows(**src)
    m1 = mutant("models_v2/gl3v/fig/kalfig.py", "with_is_without", ("M17_with=c.m17)", "M17_with=cur.m17)"))
    assert m1.rows(**src) != base, "мутант «с калибровкой = без» отличим от честного"
    m2 = mutant("models_v2/gl3v/fig/kalfig.py", "no_tol", ("if abs(c.kl0 - cur.m17) > ext.TOL_KAL:", "if False:"))
    d = tmp_path / "b"
    d.mkdir()
    bad = write_inputs(d, kl0_shift=1e-3)
    assert m2.rows(**bad) and pytest.raises(kalfig.NoData, kalfig.rows, **bad), "мутант без сверки принимает расхождение; честный код отказывает"


# ---------- svod.sections ----------

PROC_TEXT = ("## Волна 3x (1:00)\n### Р3-A — лист с процессами строкой (`kodir`)\nВладение: `x.py`. Процессов 2.\n"
             "### Р3-B — лист с процессами отдельной строкой (`kodir`)\nПроцессов ≤ 3.\n")


def test_wave_reads_process_count_on_its_own_line():
    _, leads = sections._wave(PROC_TEXT)
    assert dict((i, n) for i, _, _, n in leads)["Р3-B"] == "3"


def test_wave_reads_process_count_at_end_of_ownership_line():
    _, leads = sections._wave(PROC_TEXT)
    assert dict((i, n) for i, _, _, n in leads)["Р3-A"] == "2"


def test_wave_process_count_mutant_anchored_at_line_start_is_caught():
    m = mutant("models_v2/gl3v/svod/sections.py", "procs_line_start", ('PROCS = re.compile(r"Процессов', 'PROCS = re.compile(r"^Процессов'))
    got = dict((i, n) for i, _, _, n in m._wave(PROC_TEXT)[1])
    assert got["Р3-A"] != "2" and got["Р3-B"] == "3", "мутант читает число только с начала строки; честный код — и в конце"


def _missing_lead_out(mod):
    root = Path(__file__).resolve().parents[1]
    _, leads = mod._wave((root / "docs/zadaniya/2026-11-27_gl3v_k3.md").read_text(encoding="utf-8"))
    return [i for i, *_ in leads if i not in mod.LEAD_OUT]


def test_every_lead_of_current_wave_has_main_output():
    assert not _missing_lead_out(sections)


def test_lead_out_mutant_with_static_dict_is_caught():
    m = mutant("models_v2/gl3v/svod/sections.py", "lead_out_empty", ("LEAD_OUT = _lead_out()", "LEAD_OUT = {}"))
    assert _missing_lead_out(m), "мутант со статичным словарём теряет выходы листов текущей волны"


def test_closed_section_lists_only_finished_with_freeze_and_processes_snapshot(tmp_path):
    from models_v2.gl3v.svod import known
    t, s, o, src = known.synth()
    lines, _, _ = sd.assemble(t, s, o, src, known._exists)
    assert not [l for l in lines if l.status in sd.FINISHED]
    assert any("Ни одна ячейка не закрыта" in x for x in sections.closed(lines, ["a.json"]))
    assert any("`a.json`" in x for x in sections.closed(lines, ["a.json"])), "манифест заморозки показан отдельной строкой"
    import dataclasses
    done = dataclasses.replace(lines[0], status="модель завершена", evidence="docs/x/GJR_FREEZE.json")
    assert any("GJR_FREEZE.json" in x and "модель завершена" in x for x in sections.closed([done], []))
    out = sections.processes(tmp_path / "нет.csv")
    assert "Журнал запусков не создан." in out
