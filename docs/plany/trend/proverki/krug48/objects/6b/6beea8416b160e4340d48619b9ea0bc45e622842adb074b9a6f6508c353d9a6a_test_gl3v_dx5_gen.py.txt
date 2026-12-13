"""Р5-DX: генератор — отказ на неизвестном флаге, вывод по цели выведен кодом, оракул не в прогнозе и не в реестре, `--check` не пишет."""
import ast
import hashlib
from pathlib import Path

import pandas as pd

from models_v2.gl3v.dx5 import build, gen, render

ROOT = Path(__file__).resolve().parents[1]
DX5 = ROOT / "models_v2/gl3v/dx5"
FORBIDDEN = {"reestr", "zapusk", "register", "wf", "fit", "engine"}  # реестр испытаний, журнал запусков, обучение/прогноз


def imported_names(src: str) -> set:
    names = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.ImportFrom):
            names |= {n.module.split(".")[-1] if n.module else ""} | {a.name for a in n.names}
        elif isinstance(n, ast.Import):
            names |= {a.name.split(".")[-1] for a in n.names}
    return names


def test_unknown_flag_and_no_flag_refuse_without_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "OUT", tmp_path)
    monkeypatch.setattr(gen, "SNAP", tmp_path / "S.json")
    for argv in (["--help"], ["--chek"], [], ["--write", "--check"]):
        assert gen.main(argv) == 2
    assert list(tmp_path.iterdir()) == []


def frame(vals: dict) -> pd.DataFrame:
    rows = [{"h": 1, "окно": "full", "набор": "компоненты", "оракул": k, "М17": v} for k, v in vals.items()]
    return pd.DataFrame(rows)


def test_verdict_derived_from_table_three_cases():
    w = {"(б) лучший постоянный выпуклый вес": 0.36, "(в) вес по бумаге": 0.35, "(г) вес по режиму σ×скачок": 0.34}
    lvl = {"(д1) (г) + идеальная калибровка уровня по году": 0.33, "(б) + идеальная калибровка уровня по году": 0.34}
    assert build.verdict(1, frame({**w, **lvl}))[0] == "не_может"
    assert build.verdict(1, frame({**w, **{k: 0.29 for k in lvl}}))[0] == "только_уровень"
    assert build.verdict(1, frame({**{k: 0.29 for k in w}, **lvl}))[0] == "может"


def test_verdict_mutation_level_row_counted_as_weights_is_caught():
    """Мутант: строка «(б) + калибровка уровня» засчитана как веса — вывод «может» вместо «только уровень»."""
    w = {"(б) лучший постоянный выпуклый вес": 0.36, "(в) вес по бумаге": 0.35, "(г) вес по режиму σ×скачок": 0.34}
    lvl = {"(д1) (г) + идеальная калибровка уровня по году": 0.29, "(б) + идеальная калибровка уровня по году": 0.29}
    assert build.verdict(1, frame({**w, **lvl}))[0] == "только_уровень"


def test_verdict_text_uses_target_not_typed_number():
    vals = {"(б) лучший постоянный выпуклый вес": 0.61, "(д1) (г) + идеальная калибровка уровня по году": 0.55}
    code, t = build.verdict(5, frame(vals).assign(h=5))
    assert code == "только_уровень" and "0.600" in t and "0.6100" in t and "0.5500" in t


def test_scanner_catches_forbidden_import_mutation():
    assert imported_names("from ..common import reestr") & FORBIDDEN
    assert not imported_names("import numpy as np\nfrom . import oracle") & FORBIDDEN


def test_oracle_modules_import_no_registry_or_forecast_code():
    for p in DX5.glob("*.py"):
        assert not imported_names(p.read_text(encoding="utf-8")) & FORBIDDEN, p.name


def test_nobody_imports_dx5_oracle_into_forecasts():
    """Оракул не попадает в прогнозы и реестр: ни один модуль репозитория вне dx5 и тестов не импортирует dx5."""
    hits = []
    for p in (ROOT / "models_v2").rglob("*.py"):
        if DX5 in p.parents:
            continue
        s = p.read_text(encoding="utf-8")
        if "dx5" in s and any(isinstance(n, (ast.Import, ast.ImportFrom)) and "dx5" in ast.unparse(n) for n in ast.walk(ast.parse(s))):
            hits.append(str(p.relative_to(ROOT)))
    assert hits == []


def test_oracles_not_written_to_registry():
    reg = ROOT / "data/regen/gl3v/reestr"
    for p in [reg] if reg.exists() else []:
        assert "DX5" not in "".join(q.read_text(encoding="utf-8", errors="ignore") for q in p.rglob("*.csv"))


def test_files_sizes_within_limits():
    for p in list(DX5.glob("*.py")) + list(ROOT.glob("tests/test_gl3v_dx5_*.py")):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 200, p.name


def test_sections_present_in_real_reports():
    assert gen.do_sections() == 0
    for h in (1, 5, 22):
        assert all(s in (gen.OUT / f"DX5_h{h}.md").read_text(encoding="utf-8") for s in render.SECTIONS)


def test_check_reads_only_and_is_green():
    files = sorted(gen.OUT.glob("DX5_*"))
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert gen.do_check() == 0
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(gen.OUT.glob("DX5_*"))}


def test_check_catches_substituted_number_in_report(tmp_path, monkeypatch):
    import shutil
    for p in gen.OUT.glob("DX5_*"):
        shutil.copy(p, tmp_path / p.name)
    monkeypatch.setattr(gen, "OUT", tmp_path)
    monkeypatch.setattr(gen, "SNAP", tmp_path / "DX5_INPUTS.json")
    md = tmp_path / "DX5_h5.md"
    s = md.read_text(encoding="utf-8")
    assert "0.6038" in s or "0.6094" in s
    md.write_text(s.replace("0.6094", "0.5994", 1) if "0.6094" in s else s.replace("0.6038", "0.5938", 1), encoding="utf-8")
    assert gen.do_check() == 1
