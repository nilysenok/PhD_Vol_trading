"""T1S2: отчёты — `--check` читает и не пишет, подмена числа в тексте и в таблице ловится, неизвестный флаг — отказ, Парето на известном ответе, ссылки файл:строка спецификации указывают на определения."""
from __future__ import annotations

import hashlib
import json
import shutil

import pandas as pd
import pytest

from models_v2.gl3v.t1s2 import s2_report as RP, s2_spec as S, s2_specdoc as SD

FILES = ("S2_DEV.md", "S2_FULL.md", "S2_SLOZHNOST.csv", "SPEC_REKOM.md", "decision.json", "timing.json", "inputs.json", "spec_refs.json", "s2_dev_variants.csv",
         "s2_full_rows.csv", "s2_full_years.csv", "s2_full_ticks.csv")


@pytest.fixture
def docs(tmp_path, monkeypatch):
    if not (S.DOCS / "decision.json").exists():
        pytest.skip("счёт ещё не выполнен")
    for n in FILES:
        if (S.DOCS / n).exists():
            shutil.copy(S.DOCS / n, tmp_path / n)
    monkeypatch.setattr(S, "DOCS", tmp_path)
    monkeypatch.setattr(SD, "REFS", tmp_path / "spec_refs.json")
    return tmp_path


def _sha(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())}


def test_check_ok_and_writes_nothing(docs):
    before = _sha(docs)
    assert RP.main(["--check"]) == 0 and _sha(docs) == before


def test_substituted_number_in_report_is_caught(docs):
    t = (docs / "S2_DEV.md").read_text(encoding="utf-8")
    assert "0.09 %" in t
    (docs / "S2_DEV.md").write_text(t.replace("0.09 %", "0.01 %", 1), encoding="utf-8")
    assert RP.main(["--check"]) == 1


def test_substituted_number_in_spec_is_caught(docs):
    t = (docs / "SPEC_REKOM.md").read_text(encoding="utf-8")
    (docs / "SPEC_REKOM.md").write_text(t.replace("**5**", "**4**", 1), encoding="utf-8")
    assert RP.main(["--check"]) == 1


def test_substituted_number_in_source_table_is_caught(docs):
    d = json.loads((docs / "decision.json").read_text(encoding="utf-8"))
    d["h1"]["steps"][1]["loss_pct"] += 0.2
    (docs / "decision.json").write_text(json.dumps(d), encoding="utf-8")
    assert RP.main(["--check"]) == 1


def test_substituted_full_row_is_caught(docs):
    r = pd.read_csv(docs / "s2_full_rows.csv")
    r.loc[0, "m17_full"] += 0.01
    r.to_csv(docs / "s2_full_rows.csv", index=False)
    assert RP.main(["--check"]) == 1


def test_unknown_flag_refused():
    assert RP.main(["--bad"]) == 2 and RP.main([]) == 2 and RP.main(["--write", "--check"]) == 2


def test_pareto_known_answer():
    T = {"ref": {f"h{h}.{k}": {"series_id": k, "m17_dev": 0.30, "m17_full": 0.40} for h in (1, 5) for k in ("exact", "current")},
         "tim": {f"h{h}.{k}": dict(fit_ms_one=1.0, pred_ms_one=0.1, fit_ms_panel=2.0, pred_ms_panel=0.2) for h in (1, 5) for k in ("exact", "current", "A", "B")},
         "fr": pd.DataFrame(), "dec": {"h1": {"steps": [{"cand": "A", "selected_kl": "KL1", "params": 5, "slopes": 3, "components": 4, "refits": 9, "refit_k": 1, "m17_simple": 0.29, "passed": True},
                                                       {"cand": "B", "selected_kl": "KL1", "params": 30, "slopes": 3, "components": 4, "refits": 9, "refit_k": 1, "m17_simple": 0.35, "passed": False}]},
                                       "h5": {"steps": []}}}
    df = RP.slozhnost(T).set_index(["h", "version"])
    assert df.loc[(1, "A + КЛ1"), "pareto"] == "да" and df.loc[(1, "B + КЛ1"), "pareto"] == "нет"  # B хуже и сложнее A
    assert df.loc[(1, "A + КЛ1"), "train_total_ms_2017_2025"] == 18.0 and df.loc[(1, "A + КЛ1"), "params_total"] == 5


def test_spec_refs_point_to_definitions_in_code():
    refs = SD.find_lines()
    assert set(refs) == set(SD.LINES)
    for k, v in refs.items():
        path, line = v.rsplit(":", 1)
        assert SD.LINES[k][1] in (S.ROOT / path).read_text(encoding="utf-8").splitlines()[int(line) - 1], k
    if SD.REFS.exists():
        saved = json.loads(SD.REFS.read_text(encoding="utf-8"))["lines"]
        assert saved == refs, "строки определений в коде сдвинулись после `--write` (переснять отчёты)"
