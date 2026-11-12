"""S-B10-IMPL-3 (Ж-260), тестировщик: боевой реестр и CHECKPOINT — ТОЛЬКО ЧТЕНИЕ (№ 145). Пока строк S-B10* в реестре нет — тесты пропущены (регистрация — лист IMPL-3).
Пять строк по id, одна `registered_at` раньше mtime любого `B10/*.parquet`, N = 863 / 3431 из своего ключа `S.B10.registered`."""
import datetime as dt
import hashlib
import json

import pandas as pd
import pytest

from models_v2.s18 import b10_reg as G
from models_v2.s18 import r_reg as RR

ROWS = pd.read_csv(G.TRIALS, comment="#", dtype=str) if G.TRIALS.exists() else pd.DataFrame(columns=["id"])
MINE = ROWS[ROWS["id"].isin(G.IDS)] if "id" in ROWS else ROWS
pytestmark = pytest.mark.skipif(MINE.empty, reason="строки S-B10* ещё не зарегистрированы")


def cp() -> dict:
    return json.loads(G.CKPT.read_text(encoding="utf-8"))


def test_five_rows_by_id_one_registered_at_and_no_duplicates():
    assert sorted(MINE["id"]) == sorted(G.IDS) and MINE["registered_at"].nunique() == 1


def test_registered_at_earlier_than_every_b10_parquet_mtime():
    t = RR._t(MINE["registered_at"].iloc[0])
    ps = sorted(G.B10_DIR.glob("*.parquet"))
    for p in ps:
        assert t < dt.datetime.fromtimestamp(p.stat().st_mtime), "реестр позже прогноза: %s" % p.name


def test_n_from_own_key_863_and_3431_when_base_is_858():
    k = cp()[G.KEY]
    assert k["rows"] == 5 and k["n"] == k["n_base"] + 5 and k["n_wide"] == k["n_wide_base"] + 10
    if k["n_base"] == 858:     # спека: база S.RCD.registered
        assert (k["n"], k["n_wide"]) == (863, 3431)


def test_own_key_time_equals_rows_time_and_prior_part_unchanged_and_other_keys_present():
    c = cp()
    k = c[G.KEY]
    assert k["registered_at"] == MINE["registered_at"].iloc[0]
    raw = G.TRIALS.read_bytes()
    assert hashlib.sha256(raw[: k["prior_bytes"]]).hexdigest() == k["prior_sha256"]
    assert "S.RCD.registered" in c and G.check() == []     # слияние ключей: прежние на месте (№ 145)


def test_real_check_is_read_only():     # № 123
    snap = lambda: [hashlib.sha256(p.read_bytes()).hexdigest() for p in (G.TRIALS, G.CKPT)]
    before = snap()
    G.check()
    assert snap() == before
