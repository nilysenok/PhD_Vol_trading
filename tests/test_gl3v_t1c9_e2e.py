"""T1 цикл 9: сквозной прогон на синтетической панели (17 бумаг) в изолированном каталоге и реестре: регистрация → dev → решение → full → HAR-C → отчёты. Боевые данные и реестр не затронуты."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from models_v2.gl3v.common import data, m17_extra, reestr
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c9 import c9_harc, c9_report as RP, c9_run as R, c9_spec as S
from models_v2.gl3v.t1s import s_calc
from tests.gl3v_t1c9_helpers import synth

REAL = reestr.REESTR


@pytest.fixture
def world(tmp_path, monkeypatch):
    p = synth(2200, tickers=data.TICKERS)
    for sc in ("dev", "full"):
        monkeypatch.setitem(engine._PANELS, sc, p)
        monkeypatch.setitem(s_calc._PANELS, sc, p)
    monkeypatch.setattr(engine, "_BASE", {})
    pr = data.pairs(p, S.H)
    pr = pr[(pr["y"] > 0) & (pr["date"].dt.year >= 2017) & (pr["tp"] <= data.CUT["dev"])]
    monkeypatch.setitem(m17_extra._KEYS, S.H, pd.MultiIndex.from_frame(pr[["date", "ticker"]]))
    for mod in (R, c9_harc):
        monkeypatch.setattr(mod, "REG_PATH", tmp_path / "REESTR.csv", raising=False)
    monkeypatch.setattr(R, "DEC", tmp_path / "decision.json")
    monkeypatch.setattr(R, "DEC_HARC", tmp_path / "harc_decision.json")
    monkeypatch.setattr(S, "DOCS", tmp_path)
    monkeypatch.setattr(S, "OUT", tmp_path / "series")
    return tmp_path


def test_end_to_end_register_dev_full_harc_and_reports(world):
    n_real = len(REAL.read_text(encoding="utf-8").splitlines())
    assert R.main(["--reg"]) == 0
    assert R.main(["--dev"]) == 0
    reg = reestr.read(R.REG_PATH)
    assert len([r for r in reg if r["kind"] == "res"]) == 7 and {r["h"] for r in reg} == {"22"}  # 7 пар цикла: результат дописан каждой; HARC22-D ждёт --harc
    order = [r["id"] for r in reg]
    assert order.index(S.PFX + "I1") < min(i for i, r in enumerate(reg) if r["kind"] == "res")  # регистрация раньше результатов
    v = pd.read_csv(world / "dev_variants.csv")
    assert list(v["variant"]) == ["I1", "I2", "CL", "CM-I1", "CM-I2"] and v["M17"].notna().all()
    dr = pd.read_csv(world / "dev_draws.csv")
    assert dr.groupby("variant").size().to_dict() == {"I1": 20, "I2": 20} and dr.groupby("variant")["lag"].nunique().to_dict() == {"I1": 20, "I2": 20}
    dec = json.loads((world / "decision.json").read_text())
    assert set(dec["accepted"]) <= set(S.VARIANTS)
    assert RP.main(["--write"]) == 0 and RP.main(["--check"]) == 0
    (world / "decision.json").write_text(json.dumps({"selected": "I1", "accepted": ["I1"], "n_dates_grid": dec["n_dates_grid"], "seed": S.SEED}))  # принятие принудительно: проверка full-пути
    assert R.main(["--full"]) == 0
    assert S.PFX + "FI1" in {r["id"] for r in reestr.read(R.REG_PATH) if r["kind"] == "reg"} and S.series_path("I1", "full").exists()
    assert R.main(["--harc"]) == 0
    ids = {r["id"] for r in reestr.read(R.REG_PATH) if r["kind"] == "res"}
    assert {S.PFX + "HARC22-D", S.PFX + "HARC22-F", S.PFX + "FI1"} <= ids and len(reestr.read(R.REG_PATH)) == 20  # 10 регистраций (8 dev + FI1 + HARC22-F) и 10 результатов
    assert RP.main(["--write"]) == 0 and RP.main(["--check"]) == 0
    assert "HAR-C (отдельно" in (world / "C9_FULL.md").read_text(encoding="utf-8")
    assert len(REAL.read_text(encoding="utf-8").splitlines()) == n_real  # боевой реестр не тронут
