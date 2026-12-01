"""Р12-R13: тест 2019 на манифестах выпуска. Свежесть снимка `T2019_FIX_SNAP.json` (класс № 178 наоборот, `REB/RASSL_T19.md`), резерв гибрида по манифесту, `t2019` в цепочке проверок."""
import json
import shutil

import pytest

from models_v2.gl3v.t2019 import run, spec

ROOT = spec.ROOT


def _manifest(release, extra_versions=()):
    v = lambda role, sid, rec, model="LightGBM": {"model": model, "role": role, "recommended": rec, "series": [f"data/{sid}.parquet"], "kl": "KL0", "series_id": sid,  # noqa: E731
                                                  "n_inputs": 1.0, "numbers": {"m17_full": 0.5}}
    return {"release": release, "versions": [v("exact", "T3c3.F3", release < 13), *extra_versions]}


def _fix(tmp_path, release, extra=()):
    d = tmp_path / "fix"
    d.mkdir(exist_ok=True)
    for h in spec.HS:
        (d / f"FIX_h{h}.json").write_text(json.dumps(_manifest(release, extra)), encoding="utf-8")
    return d


def test_snapshot_records_release_and_is_fresh_for_same_manifests(tmp_path):
    fix = _fix(tmp_path, 12)
    doc = tmp_path / "doc"
    doc.mkdir()
    spec.save_snapshot(doc, [], fix)
    assert json.loads((doc / spec.SNAP_NAME).read_text(encoding="utf-8"))["releases"] == {"1": 12, "5": 12, "22": 12}
    assert spec.stale(doc, fix) == []


def test_mutation_snapshot_of_previous_release_is_red_in_check(tmp_path):
    """Снимок R12 при манифестах R13: `t2019 --check` красный, а не зелёный по устаревшему входу."""
    doc, data = tmp_path / "doc", tmp_path / "data"
    doc.mkdir()
    spec.save_snapshot(doc, [], _fix(tmp_path, 12))
    (tmp_path / "fix13").mkdir()
    fix13 = _fix(tmp_path / "fix13", 13)
    bad = run.check(doc, data, tmp_path / "REESTR.csv", fix13)
    assert bad and all("не того выпуска" in b for b in bad) and len(bad) == 3  # по строке на горизонт
    assert "выпуск снимка 12, живой 13" in bad[0]


def test_snapshot_without_release_field_is_stale(tmp_path):
    """Старый снимок (до R13) без номера выпуска не считается свежим."""
    fix = _fix(tmp_path, 12)
    doc = tmp_path / "doc"
    doc.mkdir()
    spec.save_snapshot(doc, [], fix)
    s = json.loads((doc / spec.SNAP_NAME).read_text(encoding="utf-8"))
    s.pop("releases")
    (doc / spec.SNAP_NAME).write_text(json.dumps(s), encoding="utf-8")
    assert len(spec.stale(doc, fix)) == 3 and "не записан" in spec.stale(doc, fix)[0]


def test_reissued_manifest_same_release_is_stale(tmp_path):
    """Манифест переиздан (тот же номер, другой sha): снимок устарел."""
    fix = _fix(tmp_path, 13)
    doc = tmp_path / "doc"
    doc.mkdir()
    spec.save_snapshot(doc, [], fix)
    m = json.loads((fix / "FIX_h22.json").read_text(encoding="utf-8"))
    m["commit"] = "другой"
    (fix / "FIX_h22.json").write_text(json.dumps(m), encoding="utf-8")
    st = spec.stale(doc, fix)
    assert len(st) == 1 and "h22" in st[0] and "переиздан" in st[0]


def test_mutation_manifest_number_substituted_same_release_is_red_in_check(tmp_path):
    """Мутант «снимок с подменённым числом»: число версии в манифесте того же выпуска изменено после `--write` — `--check` красный по свежести."""
    fix = _fix(tmp_path, 13)
    doc = tmp_path / "doc"
    doc.mkdir()
    spec.save_snapshot(doc, [], fix)
    m = json.loads((fix / "FIX_h5.json").read_text(encoding="utf-8"))
    m["versions"][0]["numbers"]["m17_full"] += 0.01
    (fix / "FIX_h5.json").write_text(json.dumps(m), encoding="utf-8")
    bad = run.check(doc, tmp_path / "d", tmp_path / "R.csv", fix)
    assert len(bad) == 1 and "h5" in bad[0] and "переиздан" in bad[0]


def test_mutation_snapshot_manifest_sha_substituted_is_red_in_check(tmp_path):
    """Мутант «подменённый снимок»: в снимке подменён sha манифеста (список единиц согласован) — красный, а не зелёный."""
    fix = _fix(tmp_path, 13)
    doc = tmp_path / "doc"
    doc.mkdir()
    spec.save_snapshot(doc, [], fix)
    s = json.loads((doc / spec.SNAP_NAME).read_text(encoding="utf-8"))
    s["manifests_sha256"]["1"] = "0" * 64
    (doc / spec.SNAP_NAME).write_text(json.dumps(s), encoding="utf-8")
    bad = run.check(doc, tmp_path / "d", tmp_path / "R.csv", fix)
    assert len(bad) == 1 and "h1" in bad[0]


def test_no_snapshot_is_not_stale_message(tmp_path):
    assert spec.stale(tmp_path, _fix(tmp_path, 13)) == []  # об отсутствии снимка говорит load_snapshot
    assert run.check(tmp_path, tmp_path / "d", tmp_path / "R.csv", _fix(tmp_path, 13)) == [f"{spec.SNAP_NAME}: нет снимка единиц (сначала --write)"]


def test_live_snapshot_matches_live_manifest_or_is_red():
    """Живой выход: снимок на диске свежий (после `--write` цепочки R13) либо `--check` красный по причине свежести, а не по случайной."""
    st = spec.stale(spec.DOC)
    if st:
        assert all("не того выпуска" in x for x in st)
        assert run.check() == st
    else:
        assert json.loads((spec.DOC / spec.SNAP_NAME).read_text(encoding="utf-8"))["releases"]


def test_reserve_h22_follows_exact_unit_id_of_manifest(tmp_path):
    """Резерв гибрида h22 — точная LightGBM: до R13 `T2019.LGB.both`, при роли «простая» у рекомендованной — `T2019.LGB.exact`; h5 — HAR-C."""
    assert spec.RES_SRC[22] == ("T2019.LGB.both", "LightGBM")
    simple = {"model": "LightGBM", "role": "simple", "recommended": True, "series": ["data/UPR10.parquet"], "kl": "KL0", "series_id": "UPR10.LG22.T400",
              "n_inputs": 1.0, "numbers": {"m17_full": 0.6}}
    harc = {"model": "HAR-C", "role": "exact", "recommended": True, "series": ["data/c.parquet"], "kl": "KL0", "series_id": "HARC", "n_inputs": 1.0, "numbers": {"m17_full": 0.6}}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    r12 = spec.res_src(_fix(tmp_path / "a", 12, [harc]))
    r13 = spec.res_src(_fix(tmp_path / "b", 13, [simple, harc]))
    assert r12[22] == ("T2019.LGB.both", "LightGBM") and r13[22] == ("T2019.LGB.exact", "LightGBM")
    assert r12[5] == r13[5] == ("T2019.HARC.both", "HAR-C")
    ids13 = {u["id"] for u in spec.fix_versions(22, tmp_path / "b" / "fix")}
    assert {"T2019.LGB.exact", "T2019.LGB.rec"} <= ids13  # обе версии LightGBM h22 в тесте 2019: точная и простая рекомендованная


def test_hyb_units_reserve_id_in_units(tmp_path):
    (tmp_path / "b").mkdir()
    harc = {"model": "HAR-C", "role": "exact", "recommended": True, "series": ["data/c.parquet"], "kl": "KL0", "series_id": "HARC", "n_inputs": 1.0, "numbers": {"m17_full": 0.6}}
    simple = {"model": "LightGBM", "role": "simple", "recommended": True, "series": ["data/U.parquet"], "kl": "KL0", "series_id": "UPR10.LG22.T400", "n_inputs": 1.0, "numbers": {"m17_full": 0.6}}
    res = {u["h"]: u["res_id"] for u in spec.hyb_units(_fix(tmp_path / "b", 13, [harc, simple])) if u["src"] == "res"}
    assert res == {5: "T2019.HARC.both", 22: "T2019.LGB.exact"}


def test_t2019_check_in_chain_list():
    lines = [x.strip() for x in (ROOT / "scripts/gl3v_check_moduli.txt").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    assert "models_v2.gl3v.t2019 --check" in lines
    assert lines.index("models_v2.gl3v.t2019 --check") < lines.index("models_v2.gl3v.tab3 --check")  # перед таблицами главы, читающими T2019.csv


def test_r13_plan_names_t2019_chain_steps():
    txt = (ROOT / "docs/otchety/gl3v/FIX/FIX_R13_PLAN.md").read_text(encoding="utf-8")
    for step in ("t2019.ids --write", "t2019 --register", "t2019 --write", "t2019 --check", "tab3 --write"):
        assert step in txt, step
    assert txt.index("t2019 --write") < txt.index("tab3 --write")
