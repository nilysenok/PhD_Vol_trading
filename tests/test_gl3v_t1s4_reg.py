"""T1S4 (G1): каждый ряд `T1s4.*` записан не раньше регистрации своей пары (id, h), регистрация — с текущей карточкой; N не больше потолка; Cj h1 не регистрировалась заново. Реестр только читается."""
from __future__ import annotations

import datetime as dt

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1s4 import s4_spec as S


def _own() -> list:
    return [r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PFX)]


def parse(fname: str) -> tuple:
    """`T1s4.<имя>.<КЛ>.<окно>.h<h>.parquet` → (имя, КЛ, окно, h); имя может содержать точку (Z.P1R1)."""
    parts = fname[: -len(".parquet")].split(".")
    return ".".join(parts[1:-3]), parts[-3], parts[-2], int(parts[-1][1:])


def test_parse_known_answer():
    assert parse("T1s4.R1.KL1.dev.h1.parquet") == ("R1", "KL1", "dev", 1)
    assert parse("T1s4.Z.P1R1.KL3.full.h5.parquet") == ("Z.P1R1", "KL3", "full", 5)


def test_series_files_registered_before_written():
    files = sorted(S.OUT.glob("T1s4.*.parquet"))
    if not files:
        pytest.skip("рядов листа ещё нет (до счёта)")
    reg = {(r["id"], r["h"]): r["time"] for r in _own()}
    for f in files:
        name, _, window, h = parse(f.name)
        rid = f"{S.PFX}F{name}" if window == "full" else f"{S.PFX}{name}.KL0"
        assert (rid, str(h)) in reg, f"{f.name}: нет регистрации {rid} (h={h})"
        assert dt.datetime.fromtimestamp(f.stat().st_mtime) >= dt.datetime.fromisoformat(reg[(rid, str(h))]), f.name


def test_registrations_carry_current_card_and_n_within_bound():
    own = _own()
    if not own:
        pytest.skip("регистраций листа ещё нет")
    assert len(own) <= S.POTOLOK_N and {r["h"] for r in own} <= {"1", "5"}
    assert all(r["params_sha"] == S.card_sha() for r in own), "карточка изменена после регистрации"


def test_cj_h1_base_is_not_registered_again_and_no_dev_series_of_it():
    """Cj на h1 — ряд S3: ни регистрации `T1-S4-Cj.*` на h1, ни рядов `T1s4.Cj.*.h1`."""
    assert not [r for r in _own() if r["id"].startswith(f"{S.PFX}Cj.") and r["h"] == "1"]
    assert not list(S.OUT.glob("T1s4.Cj.*.h1.parquet"))
