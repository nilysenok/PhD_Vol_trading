"""Р7-CHK11 (классы № 178/215/222, № 182 б): закрытые full-отчёты C9, C10, C11 сверяются пересчётом из рядов под FIX своего выпуска.

Настоящие отчёты копируются в tmp (боевые файлы не пишутся). Мутанты: (а) подмена p в `C*_FULL_STATS.csv`; (б) согласованная подмена таблицы и отчёта — прежняя логика
«сверка со своей же таблицей» её пропускала; (в) номер выпуска из живого FIX. Данные только до 2025 (генераторы читают ряды full по ключам FIX, ≥ 2026 не читаются)."""
from __future__ import annotations

import shutil

import pandas as pd
import pytest

from models_v2.gl3v.stat import series as S
from models_v2.gl3v.t4c10 import ladder10 as LD10, repf10, rep10
from models_v2.gl3v.t4c11v import repf11
from models_v2.gl3v.t4c9 import ladder9 as LD9, rep9 as R9, repf9, repfix9 as FX

REAL = {"c9": (repf9, "C9_FULL", R9.DOC, LD9.HS), "c10": (repf10, "C10_FULL", rep10.DOC, LD10.CALC_HS)}


def _copy(tmp_path, monkeypatch, name):
    mod, stem, doc, hs = REAL[name]
    d = tmp_path / name
    d.mkdir()
    for f in (f"{stem}.md", f"{stem}_STATS.csv", f"{stem}.csv", f"{stem}_YEARS.csv", f"{stem}_TICK.csv"):
        shutil.copy(doc / f, d / f)
    monkeypatch.setattr(mod, "DOC", d)
    return mod, stem, d, hs


@pytest.mark.parametrize("name", REAL)
def test_real_reports_are_green_against_own_release_archive(tmp_path, monkeypatch, name):
    mod, _, d, _ = _copy(tmp_path, monkeypatch, name)
    assert R9.sync(mod.outputs(True), True, d) == []


@pytest.mark.parametrize("name", REAL)
def test_mutation_substituted_p_in_stats_csv_is_caught(tmp_path, monkeypatch, name):
    mod, stem, d, _ = _copy(tmp_path, monkeypatch, name)
    p = d / f"{stem}_STATS.csv"
    t = pd.read_csv(p, float_precision="round_trip")
    assert t.to_csv(index=False) == p.read_text(encoding="utf-8")                      # круг чтения-записи не меняет байты: красное — только от подмены
    t.loc[0, "p1"] += 0.01
    p.write_text(t.to_csv(index=False), encoding="utf-8")
    assert f"{stem}_STATS.csv" in R9.sync(mod.outputs(True), True, d)


@pytest.mark.parametrize("name", REAL)
def test_mutation_consistent_substitution_of_table_and_report_is_caught(tmp_path, monkeypatch, name):
    """Прежняя логика (после смены FIX читать таблицу из каталога отчёта) пропускала согласованную подмену p в CSV и в тексте; пересчёт из рядов — нет."""
    mod, stem, d, hs = _copy(tmp_path, monkeypatch, name)
    srs = {h: mod.series_of(h) for h in hs}
    tls = {h: repf9.tables(sr[0], sr[1], h) for h, sr in srs.items() if sr is not None}
    t = pd.read_csv(d / f"{stem}_STATS.csv", float_precision="round_trip")
    t.loc[0, "p1"] += 0.01
    t.loc[0, "p_holm"] += 0.01
    fsha = FX.recorded_sha((d / f"{stem}.md").read_text(encoding="utf-8"))
    forged = {f"{stem}.md": mod.md_of(t, tls, srs, fsha)} | mod._csv(tls, t)
    for n, s in forged.items():
        (d / n).write_text(s, encoding="utf-8")
    assert R9.sync(forged, True, d) == []                                              # прежняя проверка («отчёт против своей таблицы») была бы зелёной
    assert R9.sync(mod.outputs(True), True, d) != []                                   # пересчёт под архивом выпуска — красный


def _live_r7(tmp_path, monkeypatch):
    live = tmp_path / "FIX"
    live.mkdir()
    for h in FX.HS:
        shutil.copy(FX.archive_paths("6311809e")[h], live / f"FIX_h{h}.json")
    monkeypatch.setattr(S, "FIX", live)


def test_c11v1_release_number_comes_from_archive_not_live_fix(tmp_path, monkeypatch):
    """Живой FIX подменён выпуском R7 (иной sha и номер): запись шапки R8 по-прежнему сходится; мутант «номер из живого FIX» — красный."""
    shutil.copy(repf11.DOC / "C11V1_FULL.md", tmp_path / "C11V1_FULL.md")
    monkeypatch.setattr(repf11, "DOC", tmp_path)
    _live_r7(tmp_path, monkeypatch)
    assert FX.release_of(FX.live_paths(), 22) == "R7"
    assert R9.sync(repf11.outputs(True), True, tmp_path) == []
    real = FX.release_of
    monkeypatch.setattr(FX, "release_of", lambda paths, h: real(FX.live_paths(), h))
    assert R9.sync(repf11.outputs(True), True, tmp_path) == ["C11V1_FULL.md"]


def test_c11v1_unknown_release_sha_in_header_is_red(tmp_path, monkeypatch):
    txt = (repf11.DOC / "C11V1_FULL.md").read_text(encoding="utf-8")
    (tmp_path / "C11V1_FULL.md").write_text(txt.replace(FX.recorded_sha(txt), "0" * 16), encoding="utf-8")
    monkeypatch.setattr(repf11, "DOC", tmp_path)
    with pytest.raises(FX.FixNotFound):
        repf11.outputs(True)
