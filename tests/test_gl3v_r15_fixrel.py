"""Л21-Т (R15), механизм `common.fixrel`: манифест СВОЕГО выпуска из архива `FIX/arhiv`, не живой (классы № 178/215/222 (б)/223 (в)).

Известный ответ на синтетическом корне (в `tmp_path`, боевое дерево не трогается); отказ без архива / при чужом выпуске / при чужом коммите;
мутанты — копии исходника модуля, выполненные как отдельный модуль (подмены в `sys.modules` и в дереве нет, класс № 43/110): «нет архива → читать живой»,
«проверка выпуска снята», «проверка коммита снята»; «снимок читает живой манифест».
"""
from __future__ import annotations

import hashlib
import json
import re
import types
from pathlib import Path

import pytest

from models_v2.gl3v.common import fixrel
from models_v2.gl3v.stat import series as S

REV, RELEASE, COMMIT = "abcd1234", 12, "93f1170d"
HS = (1, 5, 22)


def _vers(h: int, tag: str) -> list:
    return [{"h": h, "model": "HAR-J", "role": "exact", "series_id": f"{tag}.{h}", "kl": "KL1", "recommended": False, "n_inputs": 3,
             "series": {f"p{h}.parquet": "aa" * 32}, "files_by_window": {"dev": [f"p{h}"]}, "numbers": {"m17_dev": 0.5 + h, "m17_full_raw": 9.9}, "лишнее": 1}]


def _hyb(h: int) -> dict:
    return {"id": f"HYB{h}", "h": h, "stage": "F", "form": "f", "special": "s", "kl": "KL0", "frame": {"file": f"hyb{h}.parquet", "forecast": "lnf", "log": True},
            "series": {f"hyb{h}.parquet": "bb" * 32}, "code": {"zzz": 1}}


def _root(tmp_path: Path, rev: str = REV, release: int = RELEASE, commit: str = COMMIT + "ffff", hybrid_h=(5,), live: bool = True) -> Path:
    """Корень: архив выпуска `rev` (release, commit внутри файла) и ЖИВОЙ манифест с другими версиями («LIVE»), который читать нельзя."""
    arh = tmp_path / fixrel.ARH_REL
    arh.mkdir(parents=True)
    for h in HS:
        d = {"release": release, "commit": commit, "h": h, "versions": _vers(h, "ARCH")} | ({"hybrid": _hyb(h)} if h in hybrid_h else {})
        (arh / f"FIX_h{h}_{rev}.json").write_text(json.dumps(d), encoding="utf-8")
    if live:
        for h in HS:
            (arh.parent / f"FIX_h{h}.json").write_text(json.dumps({"release": 99, "commit": "livelive", "h": h, "versions": _vers(h, "LIVE")}), encoding="utf-8")
    return tmp_path


def _copy_of_fixrel(pattern: str, repl: str) -> types.ModuleType:
    """Копия `fixrel.py` с одной подменой по regex (ровно одно вхождение — иначе мутант пуст) как отдельный модуль; в `sys.modules` не попадает."""
    src = Path(fixrel.__file__).read_text(encoding="utf-8")
    new, n = re.subn(pattern, repl, src)
    assert n == 1, f"мутант пуст: шаблон {pattern!r} найден {n} раз"
    mod = types.ModuleType("fixrel_mutant")
    mod.__package__, mod.__file__ = "models_v2.gl3v.common", fixrel.__file__
    exec(compile(new, "fixrel_mutant", "exec"), mod.__dict__)  # noqa: S102 — копия нашего же файла
    return mod


def violations(mod, tmp_path: Path) -> list:
    """Что нарушено в модуле `mod` (честный `fixrel` — пусто): известный ответ, отказы без архива / по иному выпуску / по иному коммиту, снимок из архива."""
    bad, root = [], _root(tmp_path)
    ld = mod.load(5, REV, release=RELEASE, commit=COMMIT, root=root)
    if ld["versions"][0]["series_id"] != "ARCH.5" or ld["release"] != RELEASE:
        bad.append("известный ответ: load вернул не архив выпуска")
    if mod.load(5, REV, root=root)["versions"][0]["series_id"] != "ARCH.5":
        bad.append("без заявки выпуска/коммита load должен читать архив")
    for name, kw in (("нет архива", dict(rev8="deadbeef")), ("иной выпуск", dict(rev8=REV, release=13)), ("иной коммит", dict(rev8=REV, commit="deadbeef"))):
        rev8 = kw.pop("rev8")
        try:
            got = mod.load(5, rev8, root=root, **kw)
            bad.append(f"{name}: отказа нет (вернул {got['versions'][0]['series_id']})")
        except mod.NoRelease:
            pass
    try:
        mod.snapshot("deadbeef", root=root)
        bad.append("snapshot без архива: отказа нет")
    except mod.NoRelease:
        pass
    return bad


def test_honest_fixrel_has_no_violations(tmp_path):
    assert violations(fixrel, tmp_path) == []


@pytest.mark.parametrize("name,pattern,repl,caught", [
    ("нет_архива_читать_живой", r'raise NoRelease\(f"h\{h\}: нет архива[^\n]*',
     'p = Path(root) / "docs/otchety/gl3v/FIX" / f"FIX_h{h}.json"', ("нет архива", "snapshot без архива")),
    ("проверка_выпуска_снята", r'd\.get\("release"\) != release', "False", ("иной выпуск",)),
    ("проверка_коммита_снята", r'not str\(d\.get\("commit", ""\)\)\.startswith\(commit\)', "False", ("иной коммит",)),
])
def test_mutants_of_fixrel_are_caught(tmp_path, name, pattern, repl, caught):
    got = violations(_copy_of_fixrel(pattern, repl), tmp_path)
    assert got, f"мутант {name} не пойман"
    assert all(any(c in g for g in got) for c in caught), (name, got)


def test_snapshot_known_answer_format_and_use_snapshot(tmp_path):
    """Снимок — в формате `series.take_snapshot`: sha файла архива, коммит из файла, версии только по `SNAP_KEYS` + `numbers.m17_dev`, `hybrid` — по `HYB_KEYS`;
    под `use_snapshot` `fix_versions` отдаёт версии архива, а не живого манифеста; контекст снимается."""
    root = _root(tmp_path)
    snap = fixrel.snapshot(REV, RELEASE, COMMIT, root)
    assert set(snap) == {"1", "5", "22"}
    for h in HS:
        p = root / fixrel.rel_path(h, REV)
        assert snap[str(h)]["manifest_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and snap[str(h)]["commit"] == COMMIT + "ffff"
        v = snap[str(h)]["versions"][0]
        assert set(v) == (set(S.SNAP_KEYS) & set(_vers(h, "x")[0])) | {"numbers"} and v["numbers"] == {"m17_dev": 0.5 + h} and v["series_id"] == f"ARCH.{h}"
    assert set(snap["5"]["hybrid"]) == set(S.HYB_KEYS) & set(_hyb(5)) and "hybrid" not in snap["1"] and snap["5"]["hybrid"]["id"] == "HYB5"
    assert S._SNAP is None
    with S.use_snapshot(snap):
        assert [v["series_id"] for v in S.fix_versions(5)] == ["ARCH.5"]
    assert S._SNAP is None


def test_snapshot_mutant_reading_live_manifest_is_caught(tmp_path):
    """Мутант: `snapshot` берёт версии из живого манифеста (`FIX_h<h>.json` рядом с архивом) — версии «LIVE», тест известного ответа это видит."""
    mod = _copy_of_fixrel(r"d = load\(h, rev8, release, commit, root\)",
                          'load(h, rev8, release, commit, root); d = json.loads((Path(root) / "docs/otchety/gl3v/FIX" / f"FIX_h{h}.json").read_text(encoding="utf-8"))')
    snap = mod.snapshot(REV, RELEASE, COMMIT, _root(tmp_path))
    assert snap["5"]["versions"][0]["series_id"] == "LIVE.5", "мутант действует"
    assert snap["5"]["versions"][0]["series_id"] != fixrel.snapshot(REV, RELEASE, COMMIT, _root(tmp_path / "x"))["5"]["versions"][0]["series_id"]


def test_real_release_archives_match_declared_release_and_commit():
    """Боевые архивы, на которые ссылаются закрытые этапы: R12 `ac7437be` (t4map), R13 `9010324d` (K1U) — выпуск и коммит внутри файла те, что заявлены; без заявки — тоже читаются."""
    for h in HS:
        assert fixrel.load(h, "ac7437be", release=12, commit="93f1170d")["release"] == 12
        assert fixrel.load(h, "9010324d", release=13)["release"] == 13
        assert fixrel.load(h, "5f5e6188", commit="fa467fc5")["commit"].startswith("fa467fc5")
    with pytest.raises(fixrel.NoRelease):
        fixrel.load(5, "ac7437be", release=13)
    with pytest.raises(fixrel.NoRelease):
        fixrel.load(5, "9010324d", release=12)
