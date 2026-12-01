"""Р12-R13 (Ж-326): гиперпараметры точных версий XGBoost и LightGBM в манифесте — из файлов-источников, не литералами; нет источника — «нет источника»."""
import json
from pathlib import Path

import pytest

from models_v2.gl3v.common import fix_h, fix_h_hp as HP, fix_h_src as S
from models_v2.gl3v.m7z import frz

EXACT = {1: ("T2S5.S1", "T3c5.F2f"), 5: ("T2S2.D1", "T3S2.R2"), 22: ("T2S4.Kc", "T3c3.F3")}


@pytest.fixture(scope="module")
def plans():
    return {h: fix_h.plan(h) for h in (1, 5, 22)}


def _exact(pl, team):
    return [v for v in pl["teams"][team]["versions"] if v["role"] == "exact"]


def test_every_exact_xgb_lgb_version_has_hp_block_on_three_horizons(plans):
    for h, (x, l) in EXACT.items():
        assert [v["series_id"] for v in _exact(plans[h], "T2")] == [x] and [v["series_id"] for v in _exact(plans[h], "T3")] == [l]
        for v in _exact(plans[h], "T2") + _exact(plans[h], "T3"):
            assert v["hp"]["id"] == v["series_id"] and v["hp"]["h"] == h and v["hp"]["sources"], f"{v['series_id']}: у блока hp нет источников"
        assert all("hp" not in v for t in ("T1", "T2", "T3") for v in plans[h]["teams"][t]["versions"] if v["role"] != "exact")  # блок только у точных


def test_xgb_hp_equal_to_sidecar_file_content(plans):
    for h, (x, _) in EXACT.items():
        hp = _exact(plans[h], "T2")[0]["hp"]
        f = next(iter(hp["sources"]))
        assert hp["params"] == json.loads((S.ROOT / f).read_text(encoding="utf-8"))["hp"] and hp["params"], f"{x}: HP не из файла {f}"
        assert frz.sha_of(S.ROOT / f) == hp["sources"][f]


def test_lgb_hp_from_dissertation_json_and_chain_spec(plans):
    for h, (_, l) in EXACT.items():
        hp = _exact(plans[h], "T3")[0]["hp"]
        pf = f"moex_volatility/models/lightgbm/params_h{h}.json"
        assert hp["params"] == json.loads((S.ROOT / pf).read_text(encoding="utf-8")) and pf in hp["sources"]
    assert _exact(plans[1], "T3")[0]["hp"]["hp_by_year"]  # chain_h1: HP по годам записаны
    assert _exact(plans[22], "T3")[0]["hp"]["hp_by_year"] is None  # chain_h22: hp_by_year пуст — не выдумывается


def test_no_source_is_stated_not_invented(plans):
    r2 = _exact(plans[5], "T3")[0]["hp"]
    assert r2["hp_by_year"] is None and "нет источника" in r2["note"]  # T3S2.R2: в служебных файлах только params_sha
    v = {"series_id": "ЧУЖАЯ", "h": 5, "model": "XGBoost"}
    assert HP.block(v)["params"] is None and "нет источника" in HP.block(v)["note"]


def test_missing_sidecar_gives_none_and_note(monkeypatch, tmp_path):
    monkeypatch.setitem(HP.SRC, "T2S4.Kc", ("xgb", [tmp_path / "нет.json"]))
    b = HP.block({"series_id": "T2S4.Kc", "h": 22, "model": "XGBoost"})
    assert b["params"] is None and b["sources"] == {} and "нет источника" in b["note"]


def test_diverging_sidecars_give_no_single_source(monkeypatch, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"hp": {"x": 1}}), encoding="utf-8")
    b.write_text(json.dumps({"hp": {"x": 2}}), encoding="utf-8")
    monkeypatch.setitem(HP.SRC, "T2S4.Kc", ("xgb", [a, b]))
    r = HP.block({"series_id": "T2S4.Kc", "h": 22, "model": "XGBoost"})
    assert r["params"] is None and "расходятся" in r["note"]


def test_check_red_when_source_changed_mutation(plans):
    v = _exact(plans[22], "T2")[0]
    fz = {"versions": [{"team": "T2", "series_id": v["series_id"], "hp": json.loads(json.dumps(v["hp"]))}]}
    assert HP.check(fz) == []
    f = next(iter(fz["versions"][0]["hp"]["sources"]))
    fz["versions"][0]["hp"]["sources"][f] = "0" * 64  # мутант: источник HP изменён после заморозки
    assert HP.check(fz) and f in HP.check(fz)[0]
    assert HP.check({"versions": [{"team": "T2", "series_id": "x"}]}) == []  # манифест до R13 — без блока hp, не красный


def test_hp_lines_in_plan_output(plans, capsys):
    fix_h.print_plan(plans[5])
    out = capsys.readouterr().out
    assert "HP точной T2S2.D1 h5" in out and "HP точной T3S2.R2 h5" in out
