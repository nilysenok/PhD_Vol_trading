"""T1S: отчёты — `--check` читает и не пишет, подмена числа ловится, Парето и сложность (43) на известном ответе."""
from __future__ import annotations

import hashlib
import shutil

import pandas as pd

from models_v2.gl3v.t1s import s_report as RP, s_spec as S

FILES = ("S_DEV.md", "S_FULL.md", "S_SLOZHNOST.csv", "decision.json", "timing.json", "s_dev_variants.csv", "s_full_rows.csv", "s_full_years.csv", "s_full_ticks.csv")


def _copy(tmp_path, monkeypatch):
    for n in FILES:
        if (S.DOCS / n).exists():
            shutil.copy(S.DOCS / n, tmp_path / n)
    monkeypatch.setattr(S, "DOCS", tmp_path)
    return tmp_path


def _sha(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())}


def test_check_ok_and_writes_nothing(tmp_path, monkeypatch):
    d = _copy(tmp_path, monkeypatch)
    before = _sha(d)
    assert RP.main(["--check"]) == 0 and _sha(d) == before


def test_substituted_number_in_report_is_caught(tmp_path, monkeypatch):
    d = _copy(tmp_path, monkeypatch)
    t = (d / "S_DEV.md").read_text(encoding="utf-8")
    assert "0.27 %" in t
    (d / "S_DEV.md").write_text(t.replace("0.27 %", "0.07 %", 1), encoding="utf-8")
    assert RP.main(["--check"]) == 1


def test_substituted_number_in_table_is_caught(tmp_path, monkeypatch):
    """Подмена числа в таблице-источнике (M17 одного варианта КЛ) — отчёт расходится с пересчётом."""
    d = _copy(tmp_path, monkeypatch)
    v = pd.read_csv(d / "s_dev_variants.csv")
    v.loc[0, "M17"] += 0.01
    v.to_csv(d / "s_dev_variants.csv", index=False)
    assert RP.main(["--check"]) == 1


def test_unknown_flag_refused():
    assert RP.main(["--bad"]) == 2 and RP.main([]) == 2


def test_pareto_known_answer():
    dec = {"h1": {"steps": [{"cand": "S1", "selected_kl": "KL1", "params": 5, "slopes": 3, "m17_simple": 0.2844, "passed": True},
                            {"cand": "S3", "selected_kl": "KL1", "params": 4, "slopes": 2, "m17_simple": 0.30, "passed": False}]},
           "h5": {"steps": []}}
    ni = pd.read_csv(RP.NIFIX)
    df = RP.slozhnost(dec, {}, ni)
    h1 = df[df["h"] == 1].set_index("version")
    assert h1.loc["S1 + КЛ1", "params_total"] == 5 and h1.loc["S3 + КЛ1", "params_total"] == 4
    assert h1.loc["S1 + КЛ1", "pareto"] == "да" and h1.loc["S3 + КЛ1", "pareto"] == "да"  # меньше параметров — не доминируется
    dom = RP.slozhnost({"h1": {"steps": [{"cand": "S3", "selected_kl": "KL1", "params": 30, "slopes": 2, "m17_simple": 0.99, "passed": False}]}, "h5": {"steps": []}}, {}, ni)
    assert dom[(dom["h"] == 1) & dom["version"].str.startswith("S3")]["pareto"].iloc[0] == "нет"  # хуже и сложнее точной
