"""Р4-T2019b: тест 2019 по снимку FIX (класс № 178/222 (б)): `--check` не зависит от живых манифестов; новые роли (59) — регистрация до счёта."""
import csv
import hashlib
import json
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2019 import run, spec

LIVE_NEW = {("T2019.LGB.both", "5"), ("T2019.XGB.both", "5"), ("T2019.XGB.both", "22")}  # пар не было в реестре до переиздания FIX
REF = {("T2019.LGB.exact", "5"): "0.3685", ("T2019.XGB.exact", "5"): "0.3644", ("T2019.XGB.exact", "22"): "0.4662"}  # прежние точные (T2019.csv до переиздания)
NEW = {("T2019.LGB.both", "5"): "0.3961", ("T2019.XGB.both", "5"): "0.4194", ("T2019.XGB.both", "22"): "0.4659"}  # = прежние `.rec` тех же рядов


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def _real_registry_guard():
    before = _sha(reestr.REESTR)
    yield
    assert _sha(reestr.REESTR) == before, "тест листа T2019b изменил боевой REESTR.csv"


@pytest.fixture(scope="module")
def old_fix(tmp_path_factory):
    """Манифесты до переиздания (c16f76d8) под рабочими именами, без подкаталога arhiv."""
    d = tmp_path_factory.mktemp("oldfix")
    for h in spec.HS:
        shutil.copy(spec.FIX_DIR / "arhiv" / f"FIX_h{h}_c16f76d8.json", d / f"FIX_h{h}.json")
    return d


@pytest.fixture(scope="module")
def _old_root(tmp_path_factory, old_fix):
    """Закрытый этап до переиздания: реестр, таблица, ряды, снимок — во временных путях."""
    root = tmp_path_factory.mktemp("t19")
    doc = root / "doc"
    doc.mkdir()
    shutil.copy(spec.DOC / "T2019_RERUN.csv", doc)  # повтор HAR-J FINAL (G5) не зависит от ролей; check требует файл
    run.register(root / "R.csv", old_fix)
    run.write(doc, root / "dat", root / "R.csv", old_fix)
    return root


@pytest.fixture
def old_state(tmp_path, _old_root):
    """Копия состояния: тест может писать."""
    shutil.copytree(_old_root, tmp_path / "s")
    r = tmp_path / "s"
    return r / "R.csv", r / "doc", r / "dat"


def _tree(*dirs):
    return {str(p): _sha(p) for d in dirs for p in sorted(d.rglob("*")) if p.is_file()}


def test_republish_check_independent_of_live_fix(old_state):
    """Расследование № 222 (б): до правки check читал живой FIX, где пар `.both` h5/h22 в реестре нет, и отказывал (xfail strict)."""
    reg, doc, dat = old_state
    assert run.check(doc, dat, reg, spec.FIX_DIR) == []


def test_check_never_touches_live_manifests(old_state, monkeypatch):
    reg, doc, dat = old_state
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("check обратился к живому FIX"))  # noqa: E731
    monkeypatch.setattr(spec, "all_units", boom)
    monkeypatch.setattr(spec, "fix_manifest", boom)
    monkeypatch.setattr(spec, "units_all", boom)
    assert run.check(doc, dat, reg, spec.FIX_DIR / "нет-такого-каталога") == []


def test_check_writes_nothing(old_state):
    reg, doc, dat = old_state
    before = _tree(doc, dat) | {"reg": _sha(reg)}
    run.check(doc, dat, reg)
    assert _tree(doc, dat) | {"reg": _sha(reg)} == before


def test_no_snapshot_and_tampered_snapshot_refuse(old_state):
    reg, doc, dat = old_state
    p = doc / spec.SNAP_NAME
    s = json.loads(p.read_text(encoding="utf-8"))
    s["units"][0]["kl"] = "KL9"  # правка списка единиц без пересчёта sha
    p.write_text(json.dumps(s), encoding="utf-8")
    assert "sha списка единиц не сошёлся" in run.check(doc, dat, reg)[0]
    p.unlink()
    assert "нет снимка" in run.check(doc, dat, reg)[0]


def test_snapshot_unit_with_substituted_number_is_caught(old_state):
    """Согласованная подмена (sha пересчитан): число манифеста в снимке не сходится с пересчётом ряда."""
    reg, doc, dat = old_state
    s = json.loads((doc / spec.SNAP_NAME).read_text(encoding="utf-8"))
    u = next(x for x in s["units"] if x["src"] == "fix")
    u["m17_full"] += 0.01
    s["units_sha256"] = hashlib.sha256(json.dumps(s["units"], sort_keys=True).encode()).hexdigest()
    (doc / spec.SNAP_NAME).write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(ValueError, match="манифест"):
        run.check(doc, dat, reg)


def test_snapshot_keeps_manifest_sha(old_state, old_fix):
    _, doc, _ = old_state
    s = json.loads((doc / spec.SNAP_NAME).read_text(encoding="utf-8"))
    assert s["manifests_sha256"] == {str(h): _sha(old_fix / f"FIX_h{h}.json") for h in spec.HS}


def test_new_roles_registered_before_compute_and_old_rows_kept_as_reference(old_state):
    reg, doc, dat = old_state
    before = _tree(doc, dat)
    with pytest.raises(SystemExit, match="не зарегистрировано"):  # живой FIX: три новые пары без регистрации
        run.write(doc, dat, reg, spec.FIX_DIR)
    assert _tree(doc, dat) == before  # отказ до первой записи
    have = run.registered(reg)
    assert run.register(reg, spec.FIX_DIR) == 3
    assert {p for p in run.registered(reg) if p not in have} == LIVE_NEW
    run.write(doc, dat, reg, spec.FIX_DIR)
    rows = {(r["id"], r["h"]): r for r in csv.DictReader(open(doc / "T2019.csv", encoding="utf-8"))}
    for k, v in NEW.items():
        assert rows[k]["tag"] == "both" and rows[k]["qlike_pool"] == v, k
    for k, v in REF.items():
        assert rows[k]["tag"] == "ref" and rows[k]["qlike_pool"] == v and "справочно" in rows[k]["note"], k
    assert {k for k, r in rows.items() if r["tag"] == "ref"} == set(REF)  # прежняя `.rec`, совпавшая рядом с `.both`, отдельной строки не даёт
    assert run.check(doc, dat, reg) == []
    md = (doc / "T2019.md").read_text(encoding="utf-8")
    assert "справочно: прежняя точная" in md and "T2019_FIX_SNAP.json" in md


def test_new_roles_series_equal_old_rec_bitwise(old_state):
    """Новая `.both` — тот же ряд, что прежняя `.rec` (манифест не менял ряды)."""
    import pandas as pd
    reg, doc, dat = old_state
    run.register(reg, spec.FIX_DIR)
    run.write(doc, dat, reg, spec.FIX_DIR)
    for new, old, h in (("LGB.both", "LGB.rec", 5), ("XGB.both", "XGB.rec", 5), ("XGB.both", "XGB.rec", 22)):
        a, b = pd.read_parquet(dat / f"T2019.{new}_h{h}.parquet"), pd.read_parquet(dat / f"T2019.{old}_h{h}.parquet")
        assert a.equals(b), (new, h)


def test_ref_units_without_archive_empty_and_exactly_three_in_live():
    assert spec.ref_units(spec.FIX_DIR / "arhiv") == []  # в каталоге архива нет подкаталога arhiv
    got = {(u["id"], str(u["h"])) for u in spec.ref_units()}
    assert got == set(REF) and all(u["tag"] == "ref" and u["was"] == "exact" for u in spec.ref_units())
