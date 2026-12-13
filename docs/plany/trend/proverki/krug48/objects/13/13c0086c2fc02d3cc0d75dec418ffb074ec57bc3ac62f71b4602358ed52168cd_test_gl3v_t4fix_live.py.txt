"""Р4-T4FIX (мутация № 222 б): закрытые отчёты гибрида t4c2/t4c3 не читают живой `FIX/FIX_h*.json`.

Живой FIX подменяется отсутствующим каталогом (любое чтение — исключение); закрытый отчёт обязан остаться зелёным.
Копии архива и манифеста — в tmp, основное дерево не меняется.
"""
from __future__ import annotations

import json
import re

import pandas as pd
import pytest

from models_v2.gl3v.t4c2 import chan, fixarch, hchan, hrun, rep

ROOT = chan.ROOT
GONE = ROOT / "no_such_live_fix_dir"
PAIRS = {5: dict(H=0.6106, X=0.6321, L=0.6474)}


def _no_live(monkeypatch):
    """Живой FIX недоступен: каталог и пути-константы модулей указывают в пустоту (`raising=False` — после правки констант может не быть)."""
    monkeypatch.setattr(hchan, "FIX_DIR", GONE, raising=False)
    monkeypatch.setattr(rep, "FIX", GONE / "FIX_h5.json", raising=False)
    if hasattr(fixarch, "LIVE"):
        monkeypatch.setattr(fixarch, "LIVE", GONE)


def test_check_fix_h5_uses_closed_manifest_not_live(monkeypatch):
    _no_live(monkeypatch)
    m = pd.Series(PAIRS[5])
    rep.check_fix(m)
    m["X"] += 0.001
    with pytest.raises(SystemExit):
        rep.check_fix(m)


def test_check_fix_h5_with_reissued_live_without_closed_version(monkeypatch, tmp_path):
    """Переизданный FIX без версии `T3c5.U5` (как после Р4-NI2): закрытая проверка не падает `KeyError`."""
    live = json.loads((ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json").read_text(encoding="utf-8"))
    live["versions"] = [v for v in live["versions"] if v["series_id"] != "T3c5.U5"]
    p = tmp_path / "FIX_h5.json"
    p.write_text(json.dumps(live), encoding="utf-8")
    monkeypatch.setattr(rep, "FIX", p, raising=False)
    rep.check_fix(pd.Series(PAIRS[5]))


@pytest.mark.parametrize("h", [1, 5, 22])
def test_gate_fixed_does_not_need_live_fix(monkeypatch, h):
    _no_live(monkeypatch)
    assert hrun.fixed(h)


@pytest.mark.parametrize("h", [1, 22])
def test_fix_path_is_archive_of_manifest_commit(h):
    man = json.loads(chan.manifest_path(h).read_text(encoding="utf-8"))
    p = hchan.fix_path(h)
    assert p.parent.name == "arhiv" and man["commit"][:8] in p.name
    assert json.loads(p.read_text(encoding="utf-8"))["commit"] == man["commit"]


def test_h5_report_check_green_without_live_fix(monkeypatch):
    _no_live(monkeypatch)
    rep.main(["--check"])


def test_hrep_check_green_without_live_fix(monkeypatch):
    from models_v2.gl3v.t4c2 import hrep
    _no_live(monkeypatch)
    ch = hchan.load_manifest(1)["channels"]
    hrep.check_fix(1, pd.Series({r: ch[r]["fix_m17_full"] for r in "HXL"}))


def test_archive_sha_mismatch_refused(monkeypatch, tmp_path):
    """Подмена sha ряда в архиве FIX (манифест перечисляет файл) — `NotFrozen`."""
    src = fixarch.archive_path(1)
    a = json.loads(src.read_text(encoding="utf-8"))
    man = json.loads(chan.manifest_path(1).read_text(encoding="utf-8"))
    rel = next(iter(next(iter(man["channels"]["H"]["files"].values())))) if man["channels"]["H"].get("files") else None
    assert rel
    for v in a["versions"]:
        if v["recommended"] and rel in v["series"]:
            v["series"][rel] = "0" * 64
    monkeypatch.setattr(fixarch, "ARH", tmp_path)
    (tmp_path / src.name).write_text(json.dumps(a), encoding="utf-8")
    with pytest.raises(chan.NotFrozen):
        fixarch.load(1)


def test_archive_commit_mismatch_refused(monkeypatch, tmp_path):
    src = fixarch.archive_path(22)
    a = json.loads(src.read_text(encoding="utf-8"))
    a["commit"] = "0" * 40
    monkeypatch.setattr(fixarch, "ARH", tmp_path)
    (tmp_path / src.name).write_text(json.dumps(a), encoding="utf-8")
    with pytest.raises(chan.NotFrozen):
        fixarch.load(22)


def test_no_module_reads_live_fix_directory():
    """Статическая проверка: в `t4c2`/`t4c3` живой путь `FIX/FIX_h…` строится только в `fixarch.py` (для первой заморозки)."""
    bad = []
    for pkg in ("t4c2", "t4c3"):
        for f in sorted((ROOT / "models_v2/gl3v" / pkg).glob("*.py")):
            if f.name == "fixarch.py":
                continue
            for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                code = ln.split("#")[0]
                if re.search(r"gl3v/FIX/FIX_h|FIX_DIR\s*/|FIX_DIR\s*=", code):
                    bad.append(f"{f.name}:{i}")
    assert not bad, bad
