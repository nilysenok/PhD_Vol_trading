"""Л12-Т (№ 178/215/222 б): закрытый этап K1U считает `params_sha` по АРХИВУ манифестов R13 (`FIX/arhiv/FIX_h{1,5}_9010324d.json`), не по живому `FIX/FIX_h*.json`.

Боевое дерево и `REESTR.csv` только читаются. Копия нужных файлов — в tmp_path; подмены `ROOT`/`code_sha` — monkeypatch (без утечки, № 43/52/224 в);
мутанты кода — копии `reg.py` в tmp_path, загрузка по пути (в `sys.modules` не попадают).
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import re
import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1u import reg, spec as S

ROOT = reestr.ROOT
PKG = ROOT / "models_v2/gl3v/t4k1u"
LIVE = tuple(f"docs/otchety/gl3v/FIX/FIX_h{h}.json" for h in S.HS)
GUARDED = [ROOT / p for p in (*LIVE, *reg.FIXES, S.CARD, S.VERIFY, "docs/otchety/gl3v/REESTR.csv")]
SRC = (PKG / "reg.py").read_text(encoding="utf-8")


def _registry_sha() -> str:
    """params_sha строк K1U реестра — собственное чтение csv, не через `reestr`/`reg`."""
    with open(ROOT / "docs/otchety/gl3v/REESTR.csv", newline="", encoding="utf-8") as f:
        v = {r["params_sha"] for r in csv.DictReader(f) if r["kind"] == "reg" and r["id"].startswith("T4K1U")}
    assert len(v) == 1
    return v.pop()


def _digests() -> dict:
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in GUARDED}


def _tree(tmp: Path) -> Path:
    """Копия входов `params_sha` (карточка, VERIFY, архив) и живых FIX в одинаковой раскладке."""
    for rel in (S.CARD, S.VERIFY, *reg.FIXES, *LIVE):
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp / rel)
    return tmp


def _mutant(tmp: Path, old: str, new: str, name: str):
    assert SRC.count(old) == 1, old
    p = tmp / f"{name}.py"
    p.write_text(SRC.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"_l12t_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                                                # не в sys.modules
    return mod


def _poke(p: Path) -> None:
    p.write_bytes(p.read_bytes() + b"\n ")


def _violations(mod, tmp: Path) -> list:
    """Свойства закрытого этапа на копии дерева: пусто = все выполнены. `code_sha` подменён на боевой (код в tmp не копируем)."""
    sc = reg.code_sha()
    out = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "ROOT", _tree(tmp))
        mp.setattr(mod, "code_sha", lambda: sc)
        if mod.check() != [] or mod.params_sha() != _registry_sha():
            out.append("базовая сверка копии")
        base = mod.params_sha()
        for rel in LIVE:                                                         # (2а) живой FIX изменён — ничего не меняется
            _poke(tmp / rel)
        if mod.params_sha() != base or mod.check() != []:
            out.append("живой FIX влияет")
        _poke(tmp / reg.FIXES[0])                                                # (2б) архивный изменён — check не пуст
        if mod.check() == []:
            out.append("архив не влияет")
    return out


def test_honest_check_green_and_params_sha_equals_registry():
    assert reg.check() == []
    assert reg.params_sha() == _registry_sha() and reg.params_sha().startswith("f2de6fbe2caf")


def test_inputs_are_archive_files_not_live():
    assert reg.FIX_REL == "9010324d" and all("/FIX/arhiv/" in p for p in reg.FIXES)
    assert not set(reg.FIXES) & set(LIVE) and [Path(p).name for p in reg.input_files()[2:]] == [Path(p).name for p in reg.FIXES]


def test_honest_module_live_fix_changes_and_archive_byte(tmp_path):
    assert _violations(reg, tmp_path) == []


def test_archive_byte_changes_params_sha_and_check_on_copy(tmp_path):
    sc = reg.code_sha()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(reg, "ROOT", _tree(tmp_path))
        mp.setattr(reg, "code_sha", lambda: sc)
        before = reg.params_sha()
        _poke(tmp_path / reg.FIXES[1])
        assert reg.params_sha() != before and reg.check() != []


LIVE_LINE = 'FIXES = tuple(f"docs/otchety/gl3v/FIX/arhiv/FIX_h{h}_{FIX_REL}.json" for h in S.HS)'
MUTANTS = {
    "live_fix": (LIVE_LINE, 'FIXES = tuple(f"docs/otchety/gl3v/FIX/FIX_h{h}.json" for h in S.HS)'),
    "no_fix_names": ("name = FIX_NAMES.get(str(p.relative_to(ROOT)), p.name)", "name = p.name"),
    "no_archive_input": (LIVE_LINE, "FIXES = ()"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_is_caught(tmp_path, name):
    (tmp_path / "m").mkdir()
    mod = _mutant(tmp_path / "m", *MUTANTS[name], name)
    assert _violations(mod, tmp_path / "t")


def test_mutant_live_fix_reads_live_on_battle_tree():
    """Мутант «живой FIX» на боевом дереве: живой манифест переиздан после R13, поэтому `check()` красный (воспроизведение класса № 178/215)."""
    import tempfile
    sc = reg.code_sha()
    with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as mp:
        mod = _mutant(Path(d), *MUTANTS["live_fix"], "live_battle")
        mp.setattr(mod, "code_sha", lambda: sc)                                  # код мутанта лежит вне ROOT
        assert mod.check() != []


def _live_reads(text: str) -> list:
    """Номера строк кода (без комментариев), где строится путь живого `FIX/FIX_h…` или вызывается чтение манифеста."""
    pat = re.compile(r"FIX/FIX_h|/\s*[\"']FIX[\"']|FIX_DIR|manifest_path|fix_path|load_manifest")
    return [i for i, ln in enumerate(text.splitlines(), 1) if pat.search(ln.split("#")[0])]


def test_no_module_reads_live_fix_directory():
    """Прямых чтений живого FIX модулями `t4k1u` нет (архив `FIX/arhiv/…` не совпадает с шаблоном). Косвенные — через `t4k1/inp.py`, `stat/final_rows.py` (вне листа) — не ограничиваются."""
    direct = {f.name: _live_reads(f.read_text(encoding="utf-8")) for f in sorted(PKG.glob("*.py"))}
    assert {k: v for k, v in direct.items() if v} == {}


def test_scanner_catches_its_mutant_lines():
    assert _live_reads('P = ROOT / "docs/otchety/gl3v/FIX/FIX_h1.json"')
    assert _live_reads('p = ROOT / "docs" / "FIX" / "FIX_h5.json"')
    assert _live_reads("json.loads(hchan.fix_path(1).read_text())")
    assert _live_reads("m = chan.manifest_path(h)")
    assert not _live_reads(LIVE_LINE) and not _live_reads("x = 1  # FIX/FIX_h1.json")
    assert _live_reads(MUTANTS["live_fix"][1])


def test_run_untouched_and_patches_do_not_leak(tmp_path):
    before, orig_root, orig_sha = _digests(), reg.ROOT, reg.code_sha
    assert _violations(reg, tmp_path) == []
    assert _digests() == before                                                  # боевые FIX, архив, карточка, VERIFY, REESTR.csv — без изменений
    assert reg.ROOT is orig_root and reg.code_sha is orig_sha                    # monkeypatch снят
    assert not any(tmp_path in p.parents for p in GUARDED)                       # копии лежат только в tmp
