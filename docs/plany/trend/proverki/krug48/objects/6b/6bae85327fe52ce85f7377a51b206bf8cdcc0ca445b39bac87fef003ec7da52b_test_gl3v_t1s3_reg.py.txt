"""T1S3 (G1): каждый ряд `T1s3.*` записан не раньше регистрации своей пары, регистрация — с текущей карточкой; N не больше потолка. Реестр только читается."""
from __future__ import annotations

import datetime as dt

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1s3 import s3_spec as S


def _own() -> list:
    return [r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PFX)]


def parse(fname: str) -> tuple:
    """`T1s3.<имя>.<КЛ>.<окно>.h1.parquet` → (имя, КЛ, окно); имя может содержать точку (Z.Aj1Bp)."""
    parts = fname[: -len(".parquet")].split(".")
    return ".".join(parts[1:-3]), parts[-3], parts[-2]


def test_parse_known_answer():
    assert parse("T1s3.Cj.KL0.dev.h1.parquet") == ("Cj", "KL0", "dev")
    assert parse("T1s3.Z.Aj1Bp.KL3.full.h1.parquet") == ("Z.Aj1Bp", "KL3", "full")


def test_series_files_registered_before_written():
    files = sorted(S.OUT.glob("T1s3.*.parquet"))
    if not files:
        pytest.skip("рядов листа ещё нет (до счёта)")
    reg = {r["id"]: r["time"] for r in _own()}
    for f in files:
        name, _, window = parse(f.name)
        rid = f"{S.PFX}F{name}" if window == "full" else f"{S.PFX}{name}.KL0"
        assert rid in reg, f"{f.name}: нет регистрации {rid}"
        assert dt.datetime.fromtimestamp(f.stat().st_mtime) >= dt.datetime.fromisoformat(reg[rid]), f.name


def test_registrations_carry_current_card_and_n_within_bound():
    own = _own()
    if not own:
        pytest.skip("регистраций листа ещё нет")
    assert len(own) <= S.POTOLOK_N and all(r["h"] == "1" for r in own)
    assert all(r["params_sha"] == S.card_sha() for r in own), "карточка изменена после регистрации"
