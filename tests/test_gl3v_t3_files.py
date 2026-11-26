"""T3-T: файлы рядов (ES-файл со старым именем, перезапись), сканер HAR-J (MT3-18), граница dev (MT3-20). Запись — только в tmp."""
from __future__ import annotations

import ast
import re

import pytest

from models_v2.gl3v.common import data
from tests.gl3v_t3_helpers import T3DIR, caught, mutant, patch_params, real, use_world, world

E, C = real("eng"), real("core")
H = 5


def _run_save(monkeypatch, tmp, w, seed, **kw):
    monkeypatch.setattr(E, "OUT", tmp)
    use_world(monkeypatch, E, w)
    return E.run("T3.Z", E.mk(**kw), H, seed, years=(2019,), save=True)


def check_es_names(mod, monkeypatch, tmp):
    patch_params(monkeypatch, n=20)
    w = world(H)
    old = tmp / f"T3.Z.h{H}.es.parquet"  # прежнее имя ES-файла без seed (карточка разд. 8)
    old.write_bytes(b"old-es")
    monkeypatch.setattr(mod, "OUT", tmp)
    monkeypatch.setattr(mod, "matrix", lambda h, f: w)
    for seed in (42, 43):
        mod.run("T3.Z", mod.mk(), H, seed, years=(2019,), save=True)
    assert old.read_bytes() == b"old-es", "ES-файл со старым именем перезаписан"
    names = sorted(p.name for p in tmp.iterdir())
    es = [n for n in names if ".es." in n and n.endswith(".parquet") and n != old.name]
    assert len(es) == 2 and es == [f"T3.Z.h{H}.es.s42.parquet", f"T3.Z.h{H}.es.s43.parquet"], f"ES-файлы seeds перепутаны/слиты: {names}"
    return True


def test_es_files_per_seed_and_old_name_untouched(monkeypatch, tmp_path):
    assert check_es_names(E, monkeypatch, tmp_path)
    mod = mutant("eng", ('f"{cfg}.h{h}.es.s{seed}.parquet"', 'f"{cfg}.h{h}.es.parquet"'), tag="es_old_name")
    d = tmp_path / "m"
    d.mkdir()
    assert caught(check_es_names, mod, monkeypatch, d)


def test_second_write_with_other_spec_is_refused_not_overwritten(monkeypatch, tmp_path):
    patch_params(monkeypatch, n=20)
    w = world(H)
    _run_save(monkeypatch, tmp_path, w, 42)
    files = sorted(tmp_path.iterdir())
    before = {p.name: p.read_bytes() for p in files}
    try:
        _run_save(monkeypatch, tmp_path, w, 42, hp={"num_leaves": 3})
    except Exception:
        pass
    assert {p.name: p.read_bytes() for p in files} == before, "файлы ряда перезаписаны другой спецификацией"


def _imports(src):
    out = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.ImportFrom):
            out.append((n.module or "") + "." + ",".join(a.name for a in n.names))
        elif isinstance(n, ast.Import):
            out += [a.name for a in n.names]
    return [x for x in out if re.search(r"gl3v\.t1|gl3v\.t2|gl3v\.t4|harj|har_j|v9", x, re.I)]


def test_assert_no_harj_scanner_and_no_t1_imports():
    """MT3-18: имена HAR-J не во входе; в коде t3 нет импортов t1/HAR-J; сканер ловит подложенное имя и импорт."""
    for feats in ("diss", "pit_v3"):
        C.assert_no_harj(data.feature_names(feats, days_since=feats == "pit_v3"))
    for bad in (["rv_d", "har_forecast"], ["HJ_pred"], ["ln_v9_resid"], ["x", "HarJ"]):
        with pytest.raises(ValueError):
            C.assert_no_harj(bad)
    m = mutant("core", ('HAR_MARKERS = ("har", "hj", "v9")', "HAR_MARKERS = ()"), tag="no_markers")
    m.assert_no_harj(["har_pred"])  # мутант без маркеров пропускает имя HAR-J — pytest.raises выше его ловит
    for f in sorted(T3DIR.glob("*.py")):
        assert not _imports(f.read_text()), f"{f.name}: импорт модели других команд / HAR-J"
    assert _imports("from models_v2.gl3v.t1 import engine") and _imports("import harj_model")


def _matrix_with_2022(mod, monkeypatch):
    pan = world(H, end="2022-03-31")[0]
    monkeypatch.setattr(data, "load", lambda *a, **k: pan)
    monkeypatch.setattr(data, "feature_names", lambda *a, **k: ["x0", "x1", "x2"])
    monkeypatch.setattr(data, "pairs", lambda panel, h, scale: panel)
    mod._CACHE.clear()
    try:
        mod.matrix(H, "diss_med")
    finally:
        mod._CACHE.clear()


def test_dev_scope_matrix_asserts_no_2022(monkeypatch):
    """matrix обязан отвергать пары с датой или t⁺ ≥ 2022 (MT3-20); мутант без проверки границы пропускает."""
    with pytest.raises(AssertionError):
        _matrix_with_2022(E, monkeypatch)
    old = 'assert (pr["tp"].max() <= pd.Timestamp("2021-12-31")) and (pr["date"].max() <= pd.Timestamp("2021-12-31"))'
    assert not caught(_matrix_with_2022, mutant("eng", (old, "pass"), tag="no_scope_assert"), monkeypatch), "мутант (без границы dev) обязан пропустить 2022"
