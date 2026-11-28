"""T1S2 (G1): каждый ряд `T1s2.*` записан не раньше регистрации своей пары, регистрация — с текущей карточкой; N не больше 90. Реестр только читается."""
from __future__ import annotations

import datetime as dt

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1s2 import s2_spec as S


def _own() -> list:
    return [r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PFX)]


def parse(fname: str) -> tuple:
    """`T1s2.<кандидат>.<КЛ>.<окно>.h<h>.parquet` → (кандидат, КЛ, окно, h); имя кандидата может содержать точку (Z.C1R2F1)."""
    parts = fname[: -len(".parquet")].split(".")
    return ".".join(parts[1:-3]), parts[-3], parts[-2], parts[-1][1:]


def test_parse_known_answer():
    assert parse("T1s2.R1.KL0.dev.h5.parquet") == ("R1", "KL0", "dev", "5")
    assert parse("T1s2.Z.C1R2F1.KL3.full.h1.parquet") == ("Z.C1R2F1", "KL3", "full", "1")


def test_series_files_registered_before_written():
    files = sorted(S.OUT.glob("T1s2.*.parquet"))
    if not files:
        pytest.skip("рядов листа ещё нет (до счёта)")
    reg = {(r["id"], r["h"]): r["time"] for r in _own()}
    for f in files:
        name, _, window, h = parse(f.name)
        rid = f"{S.PFX}F{name}" if window == "full" else f"{S.PFX}{name}.KL0"
        assert (rid, h) in reg, f"{f.name}: нет регистрации {rid} h={h}"
        assert dt.datetime.fromtimestamp(f.stat().st_mtime) >= dt.datetime.fromisoformat(reg[(rid, h)]), f.name


def test_registrations_carry_current_card_and_n_within_bound():
    own = _own()
    if not own:
        pytest.skip("регистраций листа ещё нет")
    assert len(own) <= 90
    assert all(r["params_sha"] == S.card_sha() for r in own), "карточка изменена после регистрации"
