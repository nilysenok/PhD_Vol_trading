"""Р4-STAT: генераторы таблиц (`--write` / `--check`), воспроизведение старого DM, не меньшая эффективность, сложность; размеры файлов. Тесты в сеть не ходят."""
import ast
import csv
import importlib
import re
import subprocess
import sys
from pathlib import Path

import gl3v_fixt8_lib as L8
import pytest

ROOT = Path(__file__).resolve().parents[1]
STATDIR = ROOT / "models_v2/gl3v/stat"
OUT = ROOT / "docs/otchety/gl3v/STAT"
GENS = {"old_dm": "DM_STARY.md", "ni_fix": "NI_FIX.csv", "slozhnost": "SLOZHNOST.csv", "tekushchie": "DM_TEKUSHCHIE.csv"}


def test_file_and_function_sizes():
    for f in STATDIR.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 200, f.name
        lines = text.splitlines()
        for n in ast.walk(ast.parse(text)):
            if isinstance(n, ast.FunctionDef) and n.end_lineno - n.lineno + 1 > 40:
                assert "xtask: длинная" in lines[n.lineno - 1] + lines[n.lineno - 2], f"{f.name}:{n.name}"


@pytest.mark.parametrize("gen", list(GENS))
def test_unknown_flag_refuses_without_write(gen):
    out = OUT / GENS[gen]
    before = out.stat().st_mtime_ns
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", f"models_v2.gl3v.stat.{gen}", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and out.stat().st_mtime_ns == before


def test_old_dm_reproduces_printed_values():
    from models_v2.gl3v.stat import old_calc as O
    t = {h: O.decompose(h) for h in (1, 22)}
    assert round(t[1]["t_simple"], 2) == 13.55 and round(t[22]["t_simple"], 2) == 7.03
    assert round(O.decompose(5)["t_simple"], 2) == 0.16 and round(O.decompose(5)["p_simple"], 4) == 0.8729
    assert round(t[1]["t_old_rows"], 2) == 11.12 and round(t[22]["t_daily_hac"], 2) == 1.93  # A1_dm_recompute.csv
    assert all(abs(r["sum_check"]) < 1e-12 for r in t.values())


def test_old_dm_341_not_reproduced_and_p_inconsistent():
    from models_v2.gl3v.stat import old_calc as O
    hyp = O.hypotheses()
    assert abs(hyp["c_for_341"] - 0.955) > 0.005 and abs(hyp["p_of_341"] - 0.0001) > 3e-4 and all(abs(t - 3.41) > 0.01 for _, _, t in O.h5_variants())
    sib = O.sibling_files()
    assert [k for k, (a, b, _) in sib.items() if abs(a - b) > 5e-3] == [(5, "QLIKE")]


def rows(name):
    with open(OUT / GENS[name], encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_ni_fix_rows_and_known_decisions():
    r = rows("ni_fix")
    by = {(x["model"], x["h"]): x for x in r}
    assert by[("HAR-J", "1")]["accepted"] == "да" and by[("XGBoost", "1")]["accepted"] == "нет"  # потеря 0,54 % > 0,5 %
    assert all(x["verdict"].startswith("пары нет") for x in r if x["exact_id"] == "")
    for x in r:
        if x["exact_id"]:
            assert float(x["loss_pct"]) == pytest.approx(100 * (float(x["m17_simple"]) / float(x["m17_exact"]) - 1), abs=1e-6)
            assert (x["accepted"] == "да") == (x["cond_a"] == "да" and x["cond_b"] == "да")
            assert float(x["upper90_pct"]) >= float(x["loss_pct"]) - 1.0  # граница не может лежать ниже точки на пол-ширины интервала


def test_slozhnost_nn_params_known_answer_and_no_invention():
    from models_v2.gl3v.stat import slozhnost as Z
    assert Z.rnn_params("lstm") == 22272 + 33280 + 65 and Z.rnn_params("gru") == 16704 + 24960 + 65
    for x in rows("slozhnost"):
        if x["model"] in ("XGBoost", "LightGBM"):
            assert x["leaves"] == "нет файла модели" and x["depth"] == "нет файла модели" and x["params"] == "нет файла модели"
    assert any(x["trees_mean"] for x in rows("slozhnost") if x["model"] == "XGBoost")


def test_tekushchie_holm_m_and_status_rules():
    from models_v2.gl3v.stat import family
    r = rows("tekushchie")
    assert {k: sum(1 for x in r if x["family"] == k and x["window"] == "dev") for k in family.FAMILIES} == family.FAMILIES  # 9 / 9 / 3 строк на окно
    for x in r:
        if x["p1"]:
            assert x["status"] == family.status(float(x["p_holm"]), float(x["p_boot"])) and float(x["p_holm"]) >= float(x["p1"]) - 1e-12
        else:
            assert x["status"] == "нет ряда"
    assert all(x["note"].startswith("технический прогон") for x in r)
    import json
    hb5 = json.loads((OUT.parents[0] / "FIX/FIX_h5.json").read_text(encoding="utf-8"))["hybrid"]  # (109): канал h5 — из блока `hybrid` манифеста
    key = hb5["id"] if hb5.get("frame") else hb5["id"].split(".")[-1]  # R8 пишет id блока целиком (T4C8H5.F), у R7 в подписи — имя ступени
    h5 = [x for x in r if x["h"] == "5" and x["family"] == "main"]
    assert h5 and all(key in x["hybrid"] and "резерв" not in x["hybrid"].split("(")[0] for x in h5)  # h5 — канал из блока, не резерв HAR-C (мутант «канал указывает на резерв» даёт «резерв = HAR-C»)
    assert not any("резерв = HAR-C" in x["hybrid"] for x in r if x["family"] == "main")
    has22 = json.loads((OUT.parents[0] / "FIX/FIX_h22.json").read_text(encoding="utf-8")).get("hybrid")
    assert any("резерв = LightGBM" in x["hybrid"] for x in r) == (not has22)  # (67): резерв h22 = LightGBM, пока у h22 нет блока канала; с выпуском R8 канал есть, резерва нет
    assert not any(re.search(r"резерв\s*=\s*HAR-J FINAL", x["hybrid"]) for x in r)  # отменённый резерв; «HAR-J FINAL» в описании канала (LIN = C7 над HAR-J FINAL, R8) — не резерв


@pytest.mark.parametrize("gen", ["ni_fix", "slozhnost", "tekushchie"])
def test_check_passes_and_does_not_write(gen):
    mod = importlib.import_module(f"models_v2.gl3v.stat.{gen}")
    before = (OUT / GENS[gen]).stat().st_mtime_ns
    assert mod.main(["--check"]) == 0 and (OUT / GENS[gen]).stat().st_mtime_ns == before


def test_check_catches_substituted_number(tmp_path, monkeypatch):
    from models_v2.gl3v.stat import ni_fix
    text = (OUT / "NI_FIX.csv").read_text(encoding="utf-8")
    bad = tmp_path / "NI_FIX.csv"
    bad.write_text(text.replace("0.05055552885", "0.05055552886", 1), encoding="utf-8")
    monkeypatch.setattr(ni_fix, "OUT", bad)
    assert ni_fix.main(["--check"]) == 1 and bad.read_text(encoding="utf-8").count("0.05055552886") == 1


def test_tekushchie_check_independent_of_live_registry(monkeypatch):
    from models_v2.gl3v.common import reestr
    from models_v2.gl3v.stat import tekushchie
    monkeypatch.setattr(reestr, "n_program", lambda *a, **k: (_ for _ in ()).throw(AssertionError("живой реестр прочитан в --check")))
    assert tekushchie.main(["--check"]) == 0
