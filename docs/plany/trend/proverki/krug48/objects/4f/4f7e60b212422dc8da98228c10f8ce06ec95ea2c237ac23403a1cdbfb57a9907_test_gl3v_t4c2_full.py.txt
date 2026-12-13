"""Р4-H1: гибрид h1 на full — кадр (дата и t⁺ ≤ 2025-12-31), ворота регистрации, заморозка цепочки, сверка с dev, N на день регистрации, отчёт против файлов.

Реальные ряды только читаются (столбцы прогнозов, фильтр при чтении); запись — в tmp; мутанты — копии модулей в scratchpad.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from gl3v_t4c2_helpers import caught, mutant, real

FF, FR, FREP, FREG, HREP, HREG, chan = (real(n) for n in ("fullframe", "fullrun", "fullrep", "fullreg", "hrep", "hreg", "chan"))
from models_v2.gl3v.common import reestr  # noqa: E402

END = pd.Timestamp("2025-12-31")


# ---------- кадр ----------
def _frame_ok(FF_):
    fr = FF_.frame_full(1)
    assert fr["date"].max() <= END and fr["tp"].max() <= END and (fr["tp"] > fr["date"]).all(), "дата или t⁺ после 2025-12-31"
    assert fr[["lh", "lx", "ll"]].notna().all().all() and fr.groupby("ticker").size().nunique() >= 1 and fr["ticker"].nunique() == 17


def test_frame_full_h1_dates_and_tplus_within_2025():
    _frame_ok(FF)
    fr = FF.frame_full(1)
    assert fr["date"].min() == pd.Timestamp("2017-01-03") and len(fr) > 39000


def test_frame_mutant_without_tplus_filter_caught():
    m = mutant("fullframe", ('+ ([("tp", "<=", END)] if has_tp else [])', "+ []"), tag="no_tp_filter")
    with pytest.raises(chan.SpecMismatch):
        m.frame_full(1)


def test_frame_mutant_without_date_filter_caught():
    m = mutant("fullframe", ('[("date", "<=", END), ("date", ">=", FROM)] + ([("tp"', '[("date", ">=", FROM)] + ([("tp"'), tag="no_date_filter")
    with pytest.raises((AssertionError, chan.SpecMismatch)):
        _frame_ok(m)


def test_target_o_reads_only_rows_with_tplus_before_2026():
    s = FF.target_o(1)
    assert s.index.get_level_values("date").max() <= END and s.notna().all() and (s >= 0).all()


def test_restrict_refuses_extra_key_that_is_not_last_date():
    base = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03"]), "ticker": "A"})
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]), "ticker": "A", "lf": 0.0, "lf0": 0.0})
    assert len(FF._restrict(d, base, "L")) == 2
    d2 = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]), "ticker": "A", "lf": 0.0, "lf0": 0.0})
    base2 = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-06"]), "ticker": "A"})
    with pytest.raises(chan.SpecMismatch):
        FF._restrict(d2, base2, "L")


# ---------- ворота, заморозка, сверка с dev ----------
def test_gate_refuses_without_registration(monkeypatch):
    monkeypatch.setattr(FR.fullreg, "registered", lambda path=None: set())
    with pytest.raises(chan.NotFrozen):
        FR.gate()


def test_dev_unit_refuses_other_chain(tmp_path, monkeypatch):
    u = pickle.load(open(FR.DEV, "rb"))
    for chain, b0 in (([], "L"), (["D1"], "X"), (["W1", "D1"], "L")):
        p = tmp_path / f"u_{b0}_{len(chain)}.pkl"
        pickle.dump({**u, "chain": chain, "b0": b0}, open(p, "wb"))
        monkeypatch.setattr(FR, "DEV", p)
        with pytest.raises(chan.NotFrozen):
            FR.dev_unit()


def _fake(dev_diff: float) -> dict:
    n = 5
    key = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n), "ticker": "A", "y": np.arange(1.0, n + 1)})
    fr = key.copy()
    ser = {"F": np.arange(float(n)), "H": np.arange(float(n))}
    u = {"key": key, "series": {"F": np.arange(float(n)) + dev_diff, "H": np.arange(float(n))}}
    return dict(fr=fr, ser=ser, u=u)


def test_dev_check_zero_on_equal_and_nonzero_on_shifted_series():
    a, b = _fake(0.0), _fake(1e-9)
    assert FR.dev_check(a["fr"], a["ser"], a["u"])["F"] == 0.0
    assert FR.dev_check(b["fr"], b["ser"], b["u"])["F"] == pytest.approx(1e-9)


def test_save_refuses_when_dev_check_not_bitwise(tmp_path, monkeypatch):
    monkeypatch.setattr(FR, "PKL", tmp_path / "x.pkl")
    monkeypatch.setattr(FR, "PQ", tmp_path / "x.parquet")
    with pytest.raises(RuntimeError):
        FR.save({"dev_check": {"n_common": 1, "n_dev": 1, "F": 1e-9}})
    assert not (tmp_path / "x.pkl").exists()


def test_real_result_equals_dev_bitwise_and_chain_is_frozen():
    r = FREP.load()
    dc = r["dev_check"]
    assert r["chain"] == ["D1"] and r["b0"] == "L" and dc["n_common"] == dc["n_dev"] > 20000
    assert all(v == 0.0 for k, v in dc.items() if k not in ("n_common", "n_dev"))
    assert r["key"]["tp"].max() <= END and r["key"]["date"].max() <= END
    assert set(FREG.IDS) <= FREG.registered()


# ---------- N на день регистрации (класс № 178/215) ----------
def _rows(ids, later):
    base = [{"kind": "reg", "id": i, "h": "1", "scope": "dev"} for i in ids]
    return base + [{"kind": "reg", "id": i, "h": "1", "scope": "full"} for i in later]


def test_hrep_n_registered_does_not_move_with_later_full_ids(monkeypatch):
    ids = HREG.ids(1)
    monkeypatch.setattr(HREP.reestr, "n_prior", lambda *a, **k: 100)
    monkeypatch.setattr(HREP.reestr, "read", lambda *a, **k: _rows(ids, []))
    n0 = HREP.n_registered(1)
    monkeypatch.setattr(HREP.reestr, "read", lambda *a, **k: _rows(ids, FREG.IDS))
    assert HREP.n_registered(1) == n0 == len(ids) + 100


def test_hrep_n_registered_prefix_mutant_caught(monkeypatch):
    m = mutant("hrep", ('r["id"] in own', 'r["id"].startswith(hreg.prefix(h))'), tag="prefix_n")
    ids = HREG.ids(1)
    monkeypatch.setattr(m.reestr, "n_prior", lambda *a, **k: 0)
    monkeypatch.setattr(m.reestr, "read", lambda *a, **k: _rows(ids, FREG.IDS))
    assert m.n_registered(1) != len(ids)


def test_fullrep_n_at_registration_is_fixed_by_last_full_id(monkeypatch):
    rows = _rows(HREG.ids(1), FREG.IDS)
    monkeypatch.setattr(FREP.reestr, "n_prior", lambda *a, **k: 7)
    monkeypatch.setattr(FREP.reestr, "read", lambda *a, **k: rows)
    n0 = FREP.n_at_registration()
    monkeypatch.setattr(FREP.reestr, "read", lambda *a, **k: rows + [{"kind": "reg", "id": "ЧУЖОЙ", "h": "5", "scope": "dev"}])
    assert FREP.n_at_registration() == n0 == len(rows) + 7


# ---------- отчёт против файлов ----------
def test_report_matches_files_and_substituted_number_caught(tmp_path, monkeypatch):
    FREP.main(["--check"])
    out = FREP.outputs(FREP.load())
    for n, s in out.items():
        (tmp_path / n).write_text(s, encoding="utf-8")
    monkeypatch.setattr(FREP, "DOC", tmp_path)
    FREP.main(["--check"])
    p = tmp_path / "C2H1_FULL.md"
    p.write_text(p.read_text(encoding="utf-8").replace("0.2998", "0.2899", 1), encoding="utf-8")
    with pytest.raises(SystemExit):
        FREP.main(["--check"])


def test_report_states_goal_not_reached_on_scale_o_and_flipped_sign_caught():
    r = FREP.load()
    t = FREP.tables(r)
    md = FREP.md(r, t)
    assert "цель **не достигнута**" in md and r["scale_o"]["m17"]["F"] > FREP.GOAL
    r2 = {**r, "m17": r["m17"].copy()}
    r2["m17"]["F"], r2["m17"]["L"] = r["m17"]["L"], r["m17"]["F"]
    assert FREP.md(r2, FREP.tables(r2)) != md   # перепутанные F и L меняют текст итога
