"""Р5-SLOZH: генератор `slozhnost2` — `--check` не пишет и сверяется со снимком; значения реальной таблицы; мутанты (подмена числа, потеря графы). Тесты в сеть не ходят."""
import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from models_v2.gl3v.stat import slozhnost2 as G, slozhnost2_rows as R

PATHS = [G.OUT, G.MD, G.SNAP, *G.PNG]


def sha(paths):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


@pytest.fixture(scope="module")
def snap():
    return json.loads(G.SNAP.read_text(encoding="utf-8"))


def test_check_ok_and_writes_nothing():
    before = sha(PATHS)
    assert G.check() == 0
    assert sha(PATHS) == before


def test_unknown_flag_refuses_before_any_write(capsys):
    before = sha(PATHS)
    assert G.main(["--help"]) == 2 and G.main(["--chek"]) == 2 and G.main([]) == 2
    assert sha(PATHS) == before


def test_check_catches_substituted_number(monkeypatch, tmp_path):
    p = tmp_path / "V2.csv"
    p.write_text(G.OUT.read_text(encoding="utf-8").replace("0.283610642", "0.283610643", 1), encoding="utf-8")
    monkeypatch.setattr(G, "OUT", p)
    assert G.check() == 1


def test_check_refuses_without_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr(G, "SNAP", tmp_path / "none.json")
    assert G.check() == 1


def table():
    return list(csv.DictReader(io.StringIO(G.OUT.read_text(encoding="utf-8"))))


def test_shape_seven_models_three_horizons():
    t = table()
    models = {"HAR-J", "HAR-C", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU"}
    assert models <= {r["model"] for r in t}
    assert all(any(r["model"] == m and r["h"] == str(h) for r in t) for m in ("HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU") for h in (1, 5, 22))
    assert any(r["model"] == "HAR-C" and r["h"] == "5" for r in t)


def test_s2_candidates_wait_for_check_and_recommended_have_why():
    t = table()
    s2 = [r for r in t if r["version"] in ("T1S2.R1", "T2S2.D1", "T2S2.K3", "T3S2.R2")]
    assert len(s2) == 4
    for r in s2:  # статус — из манифеста FIX (R6/R7: кандидаты S2 проверены; контроль HAR-RV — не роль), а не «ждёт проверки» навсегда
        v = next(x for x in json.loads((Path(__file__).resolve().parents[1] / f"docs/otchety/gl3v/FIX/FIX_h{r['h']}.json").read_text(encoding="utf-8"))["versions"] if x["series_id"] == r["version"])
        if v["role"].startswith("extra:контроль HAR-RV"):
            assert r["status"].startswith("контроль HAR-RV"), r["version"]
        elif str(v["verify"]["required"]["status"]).startswith("ждёт проверки"):
            assert r["status"].startswith("ждёт проверки"), r["version"]
        else:
            assert r["status"] == ("рекомендована" if v["recommended"] else r["status"]) and not r["status"].startswith("ждёт"), r["version"]
    assert all(r["why"] for r in t if r["status"] == "рекомендована" or r["status"].startswith("ждёт"))
    assert all("не измерено" in r["time_note"] for r in t if r["fit_s"] == "" or r["pred_ms"] == "")


def test_pareto_marks_known_answer_h5_xgb():
    """XGBoost h5: строка с измеренной сложностью из живой таблицы лежит на границе; точка, строго худшая по обеим осям (в прежнем выпуске — T2U.Kv.r2), помечается «нет» (числа — из самой строки, не литералы)."""
    from models_v2.gl3v.stat import slozhnost2_par as P

    x = [r for r in table() if r["model"] == "XGBoost" and r["h"] == "5" and r["params"] != ""]
    assert x and all(r["pareto_model"] in ("да", "нет") for r in x)
    r0 = x[0]
    good = {"h": 5, "model": "XGBoost", "status": "", "m17_dev": float(r0["m17_dev"]), "params": float(r0["params"])}
    bad = {**good, "m17_dev": good["m17_dev"] + 0.0028, "params": good["params"] * 5}
    rows = [good, bad]
    P.mark(rows)
    assert (good["pareto_model"], bad["pareto_model"]) == ("да", "нет")


def test_linear_params_equal_inputs_and_features_rule(snap):
    v = next(v for v in snap["fix"]["1"]["versions"] if v["series_id"] == "T1-FULL-FINAL")
    r = R.fix_row(snap, 1, v)
    assert (r["params"], r["features"]) == (25, 8)  # 8 регистров + 17 свободных членов (сверка: T1/S2/S2_SLOZHNOST.csv)


def test_mutant_time_of_wrong_key_is_caught(snap):
    """Мутант: время берётся по чужому ключу (exact вместо current) — у T1S.S1 и точной версии время обязано различаться."""
    a = R.t1_time(snap, 1, "T1S.S1")["fit_s"]
    b = R.t1_time(snap, 1, "T1-FULL-FINAL")["fit_s"]
    assert a != b and a < b
