"""R14, лист Л2б (Ж-332, Ж-328): `--check` таблиц 3.1–3.5 пересобирает их из рядов по живым манифестам, а не сверяет снимок.
Мутант «--check по снимку»: снимок и таблицы подменены согласованно — старая сверка (единицы и входы из снимка) молчит, новая краснеет."""
import json
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2019 import run, spec as t19spec
from models_v2.gl3v.tab3 import __main__ as M, render, snap as S, spec as t3spec
from models_v2.gl3v.tab3.readers import Inputs


def _check_by_snapshot_t2019(doc, data, reg, fix):
    """Мутант: прежняя логика R13 — единицы берутся из снимка `--write`, живые манифесты не пересобираются."""
    units = t19spec.load_snapshot(doc)
    csv_text, md_text, frames = run.outputs(reg, fix, doc, units)
    bad = [n for n, t in (("T2019.csv", csv_text), ("T2019.md", md_text)) if (doc / n).read_text(encoding="utf-8") != t]
    return bad


@pytest.fixture(scope="module")
def forged_t2019(tmp_path_factory):
    """Согласованная подмена: из снимка убрана единица XGBoost h1, таблица и ряды пересобраны по урезанному списку, sha списка пересчитан."""
    root = tmp_path_factory.mktemp("t19forged")
    doc, data = root / "doc", root / "dat"
    doc.mkdir()
    data.mkdir()
    shutil.copy(t19spec.DOC / "T2019_RERUN.csv", doc)
    units = t19spec.units_all()
    forged = [u for u in units if not (u["model"] == "XGBoost" and u["h"] == 1 and u["tag"] in ("rec", "both"))]
    assert len(forged) == len(units) - 1
    csv_text, md_text, frames = run.outputs(reestr.REESTR, t19spec.FIX_DIR, doc, forged)
    (doc / "T2019.csv").write_text(csv_text, encoding="utf-8")
    (doc / "T2019.md").write_text(md_text, encoding="utf-8")
    for (id_, h), fr in frames.items():
        run.series_2019(fr).to_parquet(data / f"{id_}_h{h}.parquet", index=False)
    t19spec.save_snapshot(doc, forged)
    return doc, data


def test_mutation_check_by_snapshot_passes_forged_t2019_but_real_check_catches(forged_t2019):
    doc, data = forged_t2019
    assert _check_by_snapshot_t2019(doc, data, reestr.REESTR, t19spec.FIX_DIR) == []  # мутант не видит подмены: всё согласовано со снимком
    bad = run.check(doc, data, reestr.REESTR, t19spec.FIX_DIR)
    assert bad and any("список единиц снимка не совпал" in b for b in bad)  # журнал входов расходится с живыми манифестами
    assert any("T2019.csv: файл не совпал с пересборкой" in b for b in bad)  # и таблица — не та, что пересобирается из рядов


def test_live_t2019_check_green_and_declares_tolerance():
    assert run.check() == []
    assert run.TOL_CHECK == 0.0 and "1,5·10⁻⁴" in (t19spec.DOC / "T2019.md").read_text(encoding="utf-8")


def test_t2019_check_recomputes_series_not_snapshot(tmp_path):
    """Подмена одного значения в записанном ряде 2019 краснит `--check` даже при нетронутом снимке."""
    import pandas as pd
    doc, data = tmp_path / "doc", tmp_path / "dat"
    shutil.copytree(t19spec.DOC, doc, ignore=shutil.ignore_patterns("*.pdf"))
    shutil.copytree(t19spec.OUT_DATA, data)
    p = sorted(data.glob("T2019.HARJ.*_h1.parquet"))[0]
    d = pd.read_parquet(p)
    d.loc[d.index[0], "f_s0"] *= 1.5
    d.to_parquet(p, index=False)
    bad = run.check(doc, data)
    assert any(p.name in b and "ряд не совпал" in b for b in bad)


@pytest.fixture(scope="module")
def forged_tab3(tmp_path_factory):
    """Согласованная подмена: в снимке у XGBoost h1 подставлены файлы LightGBM, таблицы пересобраны по подменённому снимку, входы (sha) не тронуты."""
    root = tmp_path_factory.mktemp("tab3forged")
    snap = S.normalized(S.build())
    vs = snap["fix"]["1"]["versions"]
    xg = next(v for v in vs if v["model"] == "XGBoost" and v["recommended"])
    lg = next(v for v in vs if v["model"] == "LightGBM" and v["recommended"])
    xg.pop("s2", None)
    xg.pop("calib", None)
    xg["files"] = lg["files"]
    if "s2" in lg:
        xg["s2"] = lg["s2"]
    out = render.build(snap, Inputs())
    for name, text in out.items():
        (root / name).write_text(text, encoding="utf-8")
    (root / "TAB3_SNAPSHOT.json").write_text(json.dumps(snap, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return root


def test_mutation_check_by_snapshot_passes_forged_tab3_but_real_check_catches(forged_tab3, monkeypatch, capsys):
    monkeypatch.setattr(t3spec, "TAB", forged_tab3)
    monkeypatch.setattr(t3spec, "SNAPSHOT", forged_tab3 / "TAB3_SNAPSHOT.json")
    snap = S.read()  # мутант: прежняя `_check` — снимок, его sha входов и пересборка по снимку
    assert S.verify(snap) == []
    assert all((forged_tab3 / n).read_text(encoding="utf-8") == t for n, t in render.build(snap, Inputs()).items())
    assert M._check() == 1  # настоящая: пересборка по живым манифестам
    text = capsys.readouterr().out
    assert "расходится с живыми манифестами" in text and "расходится с пересборкой: TAB_ITOG_" in text


def test_live_tab3_check_green(capsys):
    assert M._check() == 0
    assert "допуск 0" in capsys.readouterr().out and M.TOL_CHECK == 0.0
