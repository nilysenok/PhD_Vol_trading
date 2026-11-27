"""T3-T: реальные ряды `data/regen/gl3v/T3` и реестр — ТОЛЬКО чтение (граница dev, ES-блок, порядок «регистрация → ряд»)."""
from __future__ import annotations

import csv
import datetime
import re

import pandas as pd
import pytest

from tests.gl3v_t3_helpers import ROOT

REAL_OUT, REAL_REG = ROOT / "data/regen/gl3v/T3", ROOT / "docs/otchety/gl3v/REESTR.csv"
FILE_RE = re.compile(r"(.+)\.h(\d+)\.(?:es\.)?s\d+\.parquet$")


def _reg_times() -> dict:
    return {(r["id"], r["h"]): datetime.datetime.fromisoformat(r["time"])
            for r in csv.DictReader(open(REAL_REG, encoding="utf-8")) if r["kind"] == "reg" and r["team"] == "T3"}


def _older_than_registration(skip: str | None = None) -> set:
    reg, bad = _reg_times(), set()
    for p in REAL_OUT.glob("*.parquet"):
        m = FILE_RE.match(p.name)
        if m and m[1] != skip and (m[1], m[2]) in reg and datetime.datetime.fromtimestamp(p.stat().st_mtime) < reg[(m[1], m[2])] - datetime.timedelta(seconds=1):
            bad.add((m[1], m[2]))
    return bad


DEV_PREFIXES = ("T3.", "T3c2.")  # циклы 1–2; ряды цикла 3 и T3-FULL — по реестру


def _reg_scopes() -> dict:
    """id → scope из реестра (T3, kind == reg); один id — один scope."""
    return {r["id"]: r["scope"] for r in csv.DictReader(open(REAL_REG, encoding="utf-8")) if r["kind"] == "reg" and r["team"] == "T3"}


def _is_dev_series(name: str, scopes: dict) -> bool | None:
    """True — dev, False — full, None — не классифицирован (тест падает, а не пропускает)."""
    for sid, sc in scopes.items():
        if name.startswith(sid + ".h"):
            return sc == "dev"
    return True if name.startswith(DEV_PREFIXES) else None


def test_real_series_dev_only_and_es_blocks_before_step():
    cut = pd.Timestamp("2021-12-31")
    scopes, files = _reg_scopes(), sorted(REAL_OUT.glob("*.parquet"))
    kind = {p: _is_dev_series(p.name, scopes) for p in files}
    unknown = [p.name for p, k in kind.items() if k is None]
    assert not unknown, f"ряд не в реестре и не циклы 1–2: {unknown[:5]}"
    assert any(k is False for k in kind.values()), "в выборке нет full-рядов: фильтр не проверяется"
    bad = [p.name for p, k in kind.items() if k and pd.read_parquet(p, columns=["date"])["date"].max() > cut]
    assert not bad, f"даты ≥ 2022 в рядах dev: {bad[:5]}"
    for h in (1, 5, 22):
        es = pd.read_parquet(REAL_OUT / f"T3.S1a.r2.h{h}.es.s42.parquet")
        assert (es["date"].dt.year == es["step"] - 1).all(), f"h={h}: ES-блок шага Y не год Y−1 (D-деление)"
        assert sorted(es["step"].unique()) == [2017, 2018, 2019, 2020, 2021]


def test_real_registry_result_after_registration():
    seen, bad = set(), []
    for r in csv.DictReader(open(REAL_REG, encoding="utf-8")):
        k = (r["id"], r["h"])
        if r["kind"] == "reg":
            seen.add(k)
        elif r["team"] == "T3" and k not in seen:
            bad.append(k)
    assert not bad, f"результат без предшествующей регистрации: {bad[:5]}"


def test_real_series_not_older_than_registration_except_c1():
    """Все T3-конфигурации, кроме контроля к1 (известный дефект ниже): регистрация не позже файла (допуск 1 с)."""
    assert not _older_than_registration(skip="T3.C1"), sorted(_older_than_registration(skip="T3.C1"))


def test_real_c1_r2_files_not_older_than_registration():
    """Контроль к1 после исправления: T3.C1.r2 зарегистрирован до расчёта (допуск 1 с)."""
    reg = _reg_times()
    assert all(("T3.C1.r2", str(h)) in reg for h in (1, 5, 22)), "нет reg для T3.C1.r2"
    bad = {k for k in _older_than_registration() if k[0] == "T3.C1.r2"}
    assert not bad, sorted(bad)
    assert len(list(REAL_OUT.glob("T3.C1.r2.h*.s0.parquet"))) == 3


def test_real_c1_old_files_predate_registration_and_are_disclosed():
    """Прежние T3.C1.h*: история; файлы раньше своего reg (дефект раскрыт), r2 их заменяет."""
    bad = {k for k in _older_than_registration() if k[0] == "T3.C1"}
    assert bad == {("T3.C1", "1"), ("T3.C1", "5"), ("T3.C1", "22")}, sorted(bad)
