"""LEST HJ5: код равен карточке LESTNICA.md (§2.3 состав и порядок 24 ступеней, допуск HAR-J, пороги В2). Расхождение карточки с кодом — стоп, не подгонка.
Выборка 2026, `data/fwd*`, `OTL`, `test_locked`, `.env` пакет не открывает (скан исходников)."""
from __future__ import annotations

import re

import pandas as pd
import pytest

from models_v2.gl3v.lest_hj5 import calc, spec as S

CARD = S.CARD.read_text()


def table_rows() -> list:
    out = []
    for ln in CARD.splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if re.fullmatch(r"\d+", c[0]) and len(c) >= 15 and re.fullmatch(r"\d+", c[1]) and c[2].startswith("`"):
            out.append(c)
    return out


def first_int(s: str) -> int:
    return int(re.match(r"\d+", s).group())


def test_ladder_has_24_steps_in_card_order():
    rows = table_rows()
    assert len(rows) == 24 == len(S.LADDER)
    for c, st in zip(rows, S.LADDER):
        assert int(c[0]) == st.n
        assert c[2].strip("`").split("`")[0] == st.rid.replace("UPR12.HJ5.", "UPR12.HJ5.") and re.match(r"`([^`]+)`", c[2]).group(1) == st.rid, (c[2], st.rid)


def test_every_column_of_the_card_equals_the_code():
    for c, st in zip(table_rows(), S.LADDER):
        cfg, cx = S.cfg_of(st.raw), S.complexity(st)
        assert c[4].strip("`") == cfg.rv, st.name
        assert set(c[5].replace(" ", "").split(",")) == set(S.members(cfg)), st.name
        assert first_int(c[7]) == cx["params"] and first_int(c[8]) == cx["k"] == cfg.k, st.name
        assert [int(x) for x in re.findall(r"\d+", c[9])[:2]][0] == cx["reest"], st.name
        assert first_int(c[10]) == cx["estimates"] and first_int(c[11]) == cx["window"], st.name
        assert c[12] == {"KL0": "КЛ0", "KL1": "КЛ1", "KL2": "КЛ2"}[st.kl], st.name


def test_admission_equals_card_hj_table():
    seen = {}
    for ln in CARD.splitlines():
        m = re.match(r"\|\s*№ (\d+) · (\S+)", ln)
        if m:
            seen[int(m.group(1))] = ln.strip().strip("|").split("|")[-1].strip().startswith("допущена")
    assert len(seen) == 24
    for st in S.LADDER:
        assert seen[st.n] == S.admitted(S.cfg_of(st.raw)), st.name
    assert [st.n for st in S.LADDER if S.admitted(S.cfg_of(st.raw)) and st.n < 12] == [7, 8, 9, 10, 11]  # допущено ниже S1: 5; исключено условием: 6


def test_thresholds_equal_card_and_upr8_spec():
    assert S.GATE == 0.7178 and S.TARGET == 0.740
    assert (S.LIM_PCT, S.MIN_TICKERS, S.MIN_YEARS, S.GATE_WINDOW) == (1.0, 14, 4, "2020-02…04")
    for needle in ("0,7178", "LIM_PCT = 1.0", "MIN_TICKERS, MIN_YEARS = 14, 4", "E2P6 + КЛ1", "`T1S7.h5.Z.E2P6` (dev 0,3744, full 0,6439)"):
        assert needle in CARD, needle
    assert S.S8.CRISIS[S.GATE_WINDOW] == ("2020-02-01", "2020-04-30")
    tseli = pd.read_csv(S.ROOT / "docs/otchety/gl3v/COVERAGE/TSELI_12.csv")
    row = tseli[(tseli.iloc[:, 0] == "HAR-J") & (tseli["h"] == "h=5")].iloc[0]
    assert float(str(row["Цель"]).replace(",", ".")) == S.TARGET


def test_new_ids_are_13_five_new_and_eight_k0():
    assert [s.name for s in S.NEW_IDS if s.kind == "new"] == ["L0a", "L0b", "L1", "L2", "L3"]
    assert [s.name for s in S.NEW_IDS if s.kind == "k0"] == ["N2k0", "P1k0", "P3k0", "P4k0", "P5k0", "R2k0", "E2P6k0", "E1k0"]
    assert len(S.NEW_IDS) == 13 and len({s.rid for s in S.NEW_IDS}) == 13 and all(s.rid.startswith("UPR12.HJ5.") for s in S.NEW_IDS)


def test_every_step_has_jump_and_k_at_most_two():
    assert all(S.cfg_of(s.raw).jump and S.cfg_of(s.raw).k <= 2 for s in S.LADDER)


def test_package_never_opens_forbidden_places():
    for p in S.PKG.glob("*.py"):
        txt = p.read_text()
        for bad in ("data/fwd", "OTL", "test_locked", ".env", "scripts/gl3v_check", "--freeze", "FIX_h5.json\").write"):
            assert bad not in txt.replace("«", ""), (p.name, bad)


def frame(dates) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(dates), "ticker": "A", "rv": 1.0, "f": 1.0})


def test_guard_refuses_dates_after_2025():
    assert len(calc.guard_dates(frame(["2025-12-31"]))) == 1
    with pytest.raises(calc.Beyond2025):
        calc.guard_dates(frame(["2025-12-31", "2026-01-02"]))


def test_series_reader_refuses_2026(tmp_path):
    p = tmp_path / "x.parquet"
    frame(["2025-12-30"]).to_parquet(p)
    assert len(calc.read_series(p)) == 1
    with pytest.raises(calc.Beyond2025):
        calc.guard_dates(pd.read_parquet(p).assign(date=pd.Timestamp("2026-01-05")))
