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
PKG = {"H22-2.S3": "lgbm_h22f", "H1-5.VOL": "lgbm_h1f", "H22-11.ENS": "lgbm_h22g", "H22-18.ENSK1": "lgbm_h22k", "H5-7.SREZ": "lgbm_h5a"}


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
    assert set(_opened()) == set(PKG), "охрана должна видеть все четыре открытых ворот"


def test_closure_sha_of_every_opened_gate_equals_recorded():
    assert problems() == []


def _flip_byte(monkeypatch, suffix: str):
    """Мутант: при чтении файла, путь которого оканчивается на `suffix`, добавляется один байт."""
    real = pathlib.Path.read_bytes

    def read_bytes(self):
        data = real(self)
        return data + b"#" if self.as_posix().endswith(suffix) else data

    monkeypatch.setattr(pathlib.Path, "read_bytes", read_bytes)


@pytest.mark.parametrize("suffix,hit", [
    ("models_v2/gl3v/lgbm_itog/load.py", {"H1-5.VOL"}),            # причина дефекта: модуль lgbm_itog в замыкании h1
    ("models_v2/gl3v/common/m17.py", set(PKG)),                      # общий модуль — во всех четырёх замыканиях
])
def test_mutant_changed_closure_byte_fails_guard(monkeypatch, suffix, hit):
    assert problems() == []
    _flip_byte(monkeypatch, suffix)
    failed = {p.split(":")[0].split(" ")[0] for p in problems()}
    assert failed == hit


def test_mutant_lgbm_itog_session_module_is_outside_h1f_closure(monkeypatch):
    """Правка модулей таблиц вне замыкания (session, refs, render, tables) sha ворот не меняет."""
    for name in ("session", "refs", "render", "tables", "__main__"):
        _flip_byte(monkeypatch, f"models_v2/gl3v/lgbm_itog/{name}.py")
    assert problems() == []
