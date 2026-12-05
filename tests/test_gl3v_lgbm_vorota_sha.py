"""Охрана ворот (В9-RAZV): sha замыкания пакета ворот равен записанному в `docs/plany/lgbm/VOROTA.csv` и в результате ворот.

Причина (журнал Л-010): листы таблиц правили `lgbm_itog` после ворот h1, а `lgbm_h1f` импортирует `lgbm_itog.load` / `calc`, — sha замыкания
изменился. Тест читает только исходники и csv; данные не нужны, обучений нет.
"""
from __future__ import annotations

import csv
import importlib
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
VOROTA = REPO / "docs/plany/lgbm/VOROTA.csv"
RESULT = REPO / "docs/plany/lgbm/vorota/{}/VOROTA_REZULTAT.csv"
PKG = {"H22-2.S3": "lgbm_h22f", "H1-5.VOL": "lgbm_h1f", "H22-11.ENS": "lgbm_h22g", "H22-18.ENSK1": "lgbm_h22k", "H5-7.SREZ": "lgbm_h5a",
       "H22-11.ENS.K": "lgbm_h22m", "H22-18.ENSK1.K": "lgbm_h22m", "H1-5.OBA": "lgbm_h1g",  # строки 5–8 ворот сессии (В14-ITOG): .K — пакет h22m, OBA — h1g
       "H22-60.BAG": "lgbm_h22bagf", "H22-60.BAGK1": "lgbm_h22bagf"}  # строки 9–10 (В18-BAGF): устойчивая версия h22 и она же с сигналом K1 — пакет h22bagf
PACKAGES = sorted(set(PKG.values()))


def _last_rows() -> dict:
    """Последняя строка каждого кандидата VOROTA.csv (файл только дополняется — побеждает последняя)."""
    out: dict = {}
    with open(VOROTA, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out[r["candidate"].strip()] = r
    return out


def _opened() -> dict:
    """Кандидаты со статусом «разрешено» и существующим результатом ворот: {кандидат: (sha в VOROTA.csv, sha в результате)}."""
    got = {}
    for cand, r in _last_rows().items():
        res = pathlib.Path(str(RESULT).format(cand))
        if r["status"].strip() == "разрешено" and res.exists():
            with open(res, encoding="utf-8", newline="") as fh:
                rows = [x for x in csv.DictReader(fh) if x["candidate"] == cand]
            got[cand] = (r["code_sha256"].strip().lower(), rows[-1]["code_sha256"].strip().lower())
    return got


def _current(cand: str) -> str:
    return importlib.import_module(f"models_v2.gl3v.{PKG[cand]}.closure").code_sha()


def problems() -> list:
    """Расхождения текущего sha замыкания с записанным (пусто — ворота не тронуты)."""
    bad = []
    for cand, (vorota_sha, result_sha) in sorted(_opened().items()):
        if cand not in PKG:
            bad.append(f"{cand}: нет пакета ворот в таблице охраны")
            continue
        now = _current(cand)
        if vorota_sha != now:
            bad.append(f"{cand} ({PKG[cand]}): sha замыкания {now} ≠ VOROTA.csv {vorota_sha}")
        if result_sha != vorota_sha:
            bad.append(f"{cand}: sha в VOROTA_REZULTAT.csv {result_sha} ≠ VOROTA.csv {vorota_sha}")
    return bad


def test_opened_gates_found():
    """Число открытых ворот — по VOROTA.csv и результатам, а не слово в тексте: таблица пакетов обязана покрывать их все (и только их)."""
    assert set(_opened()) == set(PKG), f"охрана должна видеть все {len(PKG)} открытых ворот таблицы пакетов: {sorted(set(_opened()) ^ set(PKG))}"
    assert len(PKG) == 10 and len(PACKAGES) == 8


def test_closure_sha_of_every_opened_gate_equals_recorded():
    assert problems() == []


def _flip_byte(monkeypatch, suffix: str):
    """Мутант: при чтении файла, путь которого оканчивается на `suffix`, добавляется один байт."""
    real = pathlib.Path.read_bytes

    def read_bytes(self):
        data = real(self)
        return data + b"#" if self.as_posix().endswith(suffix) else data

    monkeypatch.setattr(pathlib.Path, "read_bytes", read_bytes)


# Байт в собственном `closure.py` пакета: какие ворота краснеют (замыкания вложены: h22f входит в h22g / h22k / h22m, h1f — в h1g и т. д.; измерено 05.12.2026).
# Всегда краснеют ворота самого пакета (проверка ниже не зависит от этой таблицы); точный набор — структура замыканий, она заморожена вместе с воротами.
BAGF = {"H22-60.BAG", "H22-60.BAGK1"}  # пакет ворот В18-BAGF: его замыкание содержит `closure.py` пакетов h22f и h22g (измерено `lgbm_h22bagf.closure.files()` 05.12.2026), но не h22k / h22m / h1f / h1g / h5a
OWN_HITS = {
    "lgbm_h22f": {"H22-2.S3", "H22-11.ENS", "H22-11.ENS.K", "H22-18.ENSK1", "H22-18.ENSK1.K"} | BAGF,
    "lgbm_h1f": {"H1-5.VOL", "H1-5.OBA"},
    "lgbm_h22g": {"H22-11.ENS", "H22-11.ENS.K", "H22-18.ENSK1.K"} | BAGF,
    "lgbm_h22k": {"H22-18.ENSK1"},
    "lgbm_h22m": {"H22-11.ENS.K", "H22-18.ENSK1.K"},
    "lgbm_h1g": {"H1-5.OBA"},
    "lgbm_h5a": {"H5-7.SREZ"},
    "lgbm_h22bagf": BAGF,
}


def _failed() -> set:
    return {p.split(":")[0].split(" ")[0] for p in problems()}


def test_every_package_of_the_table_has_a_mutant_row():
    assert set(OWN_HITS) == set(PACKAGES)


@pytest.mark.parametrize("pkg", PACKAGES)
def test_mutant_byte_in_own_closure_file_of_every_gate_package_fails_guard(monkeypatch, pkg):
    """Мутант на каждый пакет ворот: байт в `closure.py` пакета — красные ворота пакета (и вложенных); остальные не тронуты."""
    assert problems() == []
    _flip_byte(monkeypatch, f"models_v2/gl3v/{pkg}/closure.py")
    failed = _failed()
    own = {c for c, k in PKG.items() if k == pkg}
    assert own <= failed, f"ворота {sorted(own - failed)} пакета {pkg} не заметили правки собственного файла"
    assert failed == OWN_HITS[pkg]


@pytest.mark.parametrize("suffix,hit", [
    ("models_v2/gl3v/lgbm_itog/load.py", {"H1-5.VOL", "H1-5.OBA"}),    # причина дефекта: модуль lgbm_itog в замыканиях h1f и h1g (h1g входит в h1f)
    ("models_v2/gl3v/lgbm_itog/calc.py", {"H1-5.VOL", "H1-5.OBA"}),
    ("models_v2/gl3v/lgbm_itog/__init__.py", {"H1-5.VOL", "H1-5.OBA"}),
    ("models_v2/gl3v/common/m17.py", set(PKG)),                      # общий модуль — во всех замыканиях таблицы
])
def test_mutant_changed_closure_byte_fails_guard(monkeypatch, suffix, hit):
    assert problems() == []
    _flip_byte(monkeypatch, suffix)
    assert _failed() == hit


def test_mutant_lgbm_itog_session_module_is_outside_h1f_closure(monkeypatch):
    """Правка модулей таблиц вне замыкания (session, refs, render, tables и новые модули пакета, весь `lgbm_srav`) sha ворот не меняет."""
    frozen = {"load.py", "calc.py", "__init__.py"}
    own = sorted(f.name for f in (REPO / "models_v2/gl3v/lgbm_itog").glob("*.py") if f.name not in frozen)
    assert {"session.py", "refs.py", "render.py", "tables.py", "__main__.py"} <= set(own)
    for name in own:
        _flip_byte(monkeypatch, f"models_v2/gl3v/lgbm_itog/{name}")
    for f in (REPO / "models_v2/gl3v/lgbm_srav").glob("*.py"):
        _flip_byte(monkeypatch, f"models_v2/gl3v/lgbm_srav/{f.name}")
    assert problems() == []


FROZEN_SHA = {  # sha256 файлов пакета, входящих в замыкание h1f / h1g, в коммите ворот h1 9b63e9311 (`git show 9b63e9311:<путь> | shasum -a 256`)
    "load.py": "3e521ca15e0d9162df7b03413150b2fe2320825bf9f10f3e7cee25b580b2e8ad",
    "calc.py": "3477a92fd778474a27fcf765f730c52b4e762f72710ec10f19c49ced64960289",
    "__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}


def test_lgbm_itog_files_in_h1_closure_equal_gate_commit_bytes():
    import hashlib
    for name, sha in FROZEN_SHA.items():
        assert hashlib.sha256((REPO / "models_v2/gl3v/lgbm_itog" / name).read_bytes()).hexdigest() == sha, name
