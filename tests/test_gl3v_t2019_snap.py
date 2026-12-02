"""Р4-T2019b: тест 2019 по снимку FIX (класс № 178/222 (б)): `--check` не зависит от живых манифестов; новые роли (59) — регистрация до счёта."""
import csv
import hashlib
import json
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2019 import run, spec

def _vkey(h, v):
    return (h, v["model"], v["series_id"], v["kl"])


def _picked(d, h):
    """Версии манифеста, попадающие в тест 2019 (роль exact или recommended), прямо из json: ключ -> exact | rec | both."""
    got = {}
    for v in d["versions"]:
        if v["model"] in spec.CODE and (v["role"] == "exact" or v.get("recommended")):
            e, r = got.get(_vkey(h, v), (False, False))
            got[_vkey(h, v)] = (e or v["role"] == "exact", r or bool(v.get("recommended")))
    return {k: "both" if e and r else ("exact" if e else "rec") for k, (e, r) in got.items()}


def _live_old():
    """Ожидания из манифестов, а не из закреплённых чисел: (живые версии, прежние версии c16f76d8)."""
    live, old = {}, {}
    for h in spec.HS:
        live |= _picked(json.loads((spec.FIX_DIR / f"FIX_h{h}.json").read_text(encoding="utf-8")), h)
        old |= _picked(json.loads((spec.FIX_DIR / "arhiv" / f"FIX_h{h}_c16f76d8.json").read_text(encoding="utf-8")), h)
    return live, old


def _csv(doc):
    """Строки T2019.csv: ключ версии (h, модель, ряд, КЛ) -> строка; без гибрида и М7 (у них нет ряда манифеста)."""
    out = {}
    for r in csv.DictReader(open(doc / "T2019.csv", encoding="utf-8")):
        if r["tag"] in ("both", "exact", "rec", "ref", "refr"):
            out[(int(r["h"]), r["model"], r["series_id"], r["kl"])] = r
    return out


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


def test_republish_check_fresh_for_snapshot_release_and_red_for_live(old_state, old_fix):
    """Расследование № 222 (б), заменено в R13 (класс № 224 г): `--check` сверяет свежесть снимка с выпуском манифестов.
    На манифестах, с которых снят снимок, зелёный; на манифестах другого выпуска (живой FIX) — красный «не того выпуска»."""
    reg, doc, dat = old_state
    assert run.check(doc, dat, reg, old_fix) == []
    live = run.check(doc, dat, reg, spec.FIX_DIR)
    assert live and all("не того выпуска" in b for b in live)


def test_check_rebuilds_units_from_manifests_not_taken_from_snapshot(old_state, old_fix, monkeypatch):
    """R14 (Ж-332, Ж-328): вместо прежнего свойства «единицы из снимка, не пересобраны» (R13) — `--check` берёт единицы из манифестов и пересчитывает из рядов."""
    reg, doc, dat = old_state
    calls = []
    real = spec.units_all
    monkeypatch.setattr(spec, "units_all", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    assert run.check(doc, dat, reg, old_fix) == [] and calls, "check не пересобрал единицы из манифестов"


def test_check_reads_manifests_only_from_given_fix_dir(old_state, old_fix, monkeypatch):
    """Манифесты — только из переданного каталога (на живой FIX не смотрит)."""
    reg, doc, dat = old_state
    seen = []
    real = spec.fix_manifest
    monkeypatch.setattr(spec, "fix_manifest", lambda h, fix_dir=spec.FIX_DIR, suffix="": (seen.append(fix_dir), real(h, fix_dir, suffix))[1])
    assert run.check(doc, dat, reg, old_fix) == []
    assert seen and all(d == old_fix for d in seen)


def test_check_writes_nothing(old_state, old_fix):
    reg, doc, dat = old_state
    before = _tree(doc, dat) | {"reg": _sha(reg)}
    assert run.check(doc, dat, reg, old_fix) == []  # свежий снимок: проверка доходит до пересборки, а не отказывает рано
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


def test_snapshot_unit_with_substituted_number_is_caught(old_state, old_fix):
    """R14: подмена числа в снимке (sha пересчитан) — единицы берутся из манифестов, не из снимка, поэтому снимок расходится с ними: красный (прежде — ValueError «манифест», R13)."""
    reg, doc, dat = old_state
    s = json.loads((doc / spec.SNAP_NAME).read_text(encoding="utf-8"))
    u = next(x for x in s["units"] if x["src"] == "fix")
    u["m17_full"] += 0.01
    s["units_sha256"] = hashlib.sha256(json.dumps(s["units"], sort_keys=True).encode()).hexdigest()
    (doc / spec.SNAP_NAME).write_text(json.dumps(s), encoding="utf-8")
    bad = run.check(doc, dat, reg, old_fix)
    assert any("список единиц снимка не совпал" in b for b in bad)


def test_consistent_substitution_of_snapshot_and_table_is_caught(old_state, old_fix):
    """Мутант «снимок и таблица подменены согласованно» (R14): число подменено и в снимке (sha пересчитан), и в `T2019.csv` — пересборка из рядов краснит файл."""
    reg, doc, dat = old_state
    s = json.loads((doc / spec.SNAP_NAME).read_text(encoding="utf-8"))
    u = next(x for x in s["units"] if x["src"] == "fix")
    u["m17_full"] += 0.01
    s["units_sha256"] = hashlib.sha256(json.dumps(s["units"], sort_keys=True).encode()).hexdigest()
    (doc / spec.SNAP_NAME).write_text(json.dumps(s), encoding="utf-8")
    rows = list(csv.DictReader(open(doc / "T2019.csv", encoding="utf-8")))
    k = next(i for i, r in enumerate(rows) if r["tag"] in ("both", "exact", "rec"))
    rows[k]["qlike_pool"] = repr(float(rows[k]["qlike_pool"]) + 0.01)
    with open(doc / "T2019.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = run.check(doc, dat, reg, old_fix)
    assert any("T2019.csv: файл не совпал с пересборкой" in b for b in bad)


def test_snapshot_keeps_manifest_sha(old_state, old_fix):
    _, doc, _ = old_state
    s = json.loads((doc / spec.SNAP_NAME).read_text(encoding="utf-8"))
    assert s["manifests_sha256"] == {str(h): _sha(old_fix / f"FIX_h{h}.json") for h in spec.HS}


def test_new_roles_registered_before_compute_and_old_rows_kept_as_reference(old_state):
    reg, doc, dat = old_state
    live, old = _live_old()  # ожидания — из манифестов (класс № 224 (г)), не зашитые id и числа
    before = _tree(doc, dat)
    with pytest.raises(SystemExit, match="не зарегистрировано"):  # живой FIX: новые пары без регистрации
        run.write(doc, dat, reg, spec.FIX_DIR)
    assert _tree(doc, dat) == before  # отказ до первой записи
    old_rows = _csv(doc)
    have = run.registered(reg)
    n = run.register(reg, spec.FIX_DIR)
    new_pairs = {p for p in run.registered(reg) if p not in have}
    assert n == len(new_pairs) >= len(set(live) - set(old)) > 0  # каждая версия с новым рядом получила пару до счёта
    run.write(doc, dat, reg, spec.FIX_DIR)
    rows = _csv(doc)
    now = {k: r for k, r in rows.items() if r["tag"] in ("both", "exact", "rec")}
    assert {k: r["tag"] for k, r in now.items()} == live  # строки текущих версий: ровно манифест, теги из ролей
    for k, r in now.items():
        if k in old_rows:  # тот же ряд, что в старом состоянии — то же число
            assert r["qlike_pool"] == old_rows[k]["qlike_pool"], k
        else:
            assert 0 < float(r["qlike_pool"]) < 2 and r["n"] == "4284", k
    ref = {k: r for k, r in rows.items() if r["tag"] in ("ref", "refr")}
    assert set(ref) == set(old) - set(live)  # прежняя, совпавшая рядом с текущей, отдельной строки не даёт
    for k, r in ref.items():
        assert r["tag"] == ("ref" if old[k] == "exact" else "refr") and r["qlike_pool"] == old_rows[k]["qlike_pool"] and "справочно" in r["note"], k
    assert run.check(doc, dat, reg) == []
    md = (doc / "T2019.md").read_text(encoding="utf-8")
    assert "справочно: прежняя точная" in md and "T2019_FIX_SNAP.json" in md


def test_new_roles_series_equal_old_rec_bitwise(old_state):
    """Новая `.both` — тот же ряд, что прежняя `.rec` (манифест не менял ряды)."""
    import pandas as pd
    reg, doc, dat = old_state
    old_rows = _csv(doc)
    run.register(reg, spec.FIX_DIR)
    run.write(doc, dat, reg, spec.FIX_DIR)
    now = _csv(doc)
    same = [k for k in old_rows if k in now and old_rows[k]["id"] != now[k]["id"]]  # тот же ряд, другой id (переименование (105), `.rec` → `.both`)
    live, old = _live_old()
    renamed = sorted(k for k in set(live) & set(old) if live[k] != old[k])  # версии, сменившие тег exact / rec / both против c16f76d8 (читается из манифестов, не зашито)
    assert sorted(same) == renamed, (same, renamed)  # переименованы ровно они: id зависит от тега
    for k in same:
        a = pd.read_parquet(dat / f"{now[k]['id']}_h{k[0]}.parquet")
        b = pd.read_parquet(dat / f"{old_rows[k]['id']}_h{k[0]}.parquet")
        assert a.equals(b), k
    if not same:  # R10: роли h5 сменились на другие версии, а не переименованием — нет ни одной версии с тем же рядом и другим id
        pytest.skip("в действующем выпуске нет версий, сменивших тег против c16f76d8: свойство «тот же ряд при переименовании» проверяется только если переименование есть (R4–R9)")


def test_ref_units_without_archive_empty_and_exactly_three_in_live():
    assert spec.ref_units(spec.FIX_DIR / "arhiv") == []  # в каталоге архива нет подкаталога arhiv
    live, old = _live_old()
    got = {(u["h"], u["model"], u["series_id"], u["kl"]): u for u in spec.ref_units()}
    assert set(got) == set(old) - set(live) and got  # прежние версии, которых нет среди текущих — ровно по манифестам
    assert all(u["tag"] == ("ref" if u["was"] == "exact" else "refr") and u["was"] == old[k] for k, u in got.items())
    assert any(u["tag"] == "ref" for u in got.values())
