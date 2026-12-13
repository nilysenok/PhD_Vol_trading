"""Р7-CHK11 (классы № 178/215/222): выпуск FIX закрытого full-отчёта C9–C11 находится по sha из его шапки (архив своего выпуска), не по живому каталогу.

Образец мутации — «всё из живого FIX»: подмена `resolve` на живые манифесты ломает номер выпуска и sha отчёта. Только чтение."""
from __future__ import annotations

import json
import shutil

import pytest

from models_v2.gl3v.stat import series as S
from models_v2.gl3v.t4c9 import rep9, repf9, repfix9 as FX

HEADERS = {
    "c9": "…ключи FIX (снимок C8). FIX на момент записи: sha b2353215a4181cb6. FIX не выпускается…",
    "c10": "…params_sha 628624e2a1bc (из записи). FIX на момент записи: sha b2353215a4181cb6. FIX не выпускается: выпуск — интегратор…",
    "c11v1": "…FIX на момент записи: выпуск R8, sha b2353215a4181cb6. FIX не выпускается…",
}
REC = "b2353215a4181cb6"                                                              # sha манифестов R8 (запись шапок C9, C10, C11В1)


@pytest.mark.parametrize("name", HEADERS)
def test_recorded_sha_parsed_from_every_header_format(name):
    assert FX.recorded_sha(HEADERS[name]) == REC
    assert FX.recorded_sha("в шапке нет строки о FIX") is None


def test_release_found_by_recorded_sha_is_archive_not_live():
    paths = FX.resolve(REC)
    assert all("/arhiv/" in str(p) and p.name.endswith("_5c425631.json") for p in paths.values())
    assert FX.sha_of(paths) == REC and FX.release_of(paths, 22) == "R8" == FX.release_of(paths, 1)


def test_live_release_is_resolved_by_its_own_sha_when_not_archived(tmp_path, monkeypatch):
    """Текущий (ещё не архивированный) выпуск находится среди живых манифестов; чужой sha — отказ."""
    live = tmp_path / "FIX"
    live.mkdir()
    for h in FX.HS:
        shutil.copy(FX.archive_paths("6311809e")[h], live / f"FIX_h{h}.json")
    monkeypatch.setattr(S, "FIX", live)
    monkeypatch.setattr(FX, "ARH", tmp_path / "нет_архива")
    sha = FX.sha_of(FX.live_paths())
    assert FX.resolve(sha) == FX.live_paths() and FX.release_of(FX.live_paths(), 22) == "R7"
    with pytest.raises(FX.FixNotFound):
        FX.resolve("0" * 16)


def test_unknown_recorded_sha_makes_check_red_not_silent(tmp_path):
    md = tmp_path / "X.md"
    md.write_text("FIX на момент записи: sha 0123456789abcdef.", encoding="utf-8")
    with pytest.raises(FX.FixNotFound):
        FX.of_report(md, True)
    live_paths, live_sha = FX.of_report(md, False)                                 # запись нового отчёта — живой выпуск
    assert live_paths == FX.live_paths() and live_sha == FX.sha_of(FX.live_paths())


def test_of_report_check_uses_header_release_and_write_uses_live(tmp_path):
    md = tmp_path / "X.md"
    md.write_text(HEADERS["c9"], encoding="utf-8")
    paths, sha = FX.of_report(md, True)
    assert sha == REC and FX.release_of(paths, 22) == "R8"
    assert FX.of_report(tmp_path / "нет.md", True)[1] == FX.sha_of(FX.live_paths())    # файла нет — как запись: живой


def test_repf9_fix_sha_is_live_sha_of_one_definition():
    assert repf9.fix_sha() == FX.sha_of(FX.live_paths())


def test_snapshot_of_live_equals_series_take_snapshot():
    """Снимок архива строится так же, как `series.take_snapshot` (иначе пересчёт под архивом шёл бы по другим полям)."""
    assert FX.snapshot_of(FX.live_paths()) == S.take_snapshot()


def test_snapshot_of_archive_has_release_versions_not_live():
    snap = FX.snapshot_of(FX.resolve(REC))
    arch = json.loads(FX.resolve(REC)[22].read_text(encoding="utf-8"))
    assert [v["series_id"] for v in snap["22"]["versions"]] == [v["series_id"] for v in arch["versions"]]
    assert snap["22"]["commit"] == arch["commit"] and snap["1"]["hybrid"]["frame"]


def test_mutation_resolve_from_live_is_caught(monkeypatch):
    """Мутант: `resolve` всегда отдаёт живой FIX. Номер выпуска и sha шапки перестают совпадать с записанными."""
    assert FX.release_of(FX.resolve(REC), 22) == "R8"
    monkeypatch.setattr(FX, "resolve", lambda sha: FX.live_paths())
    paths, sha = FX.of_report(rep9.DOC / "C9_FULL.md", True)
    assert FX.sha_of(paths) != REC or FX.release_of(paths, 22) != "R8"
