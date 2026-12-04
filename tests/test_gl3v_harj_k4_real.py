"""HARJ-K4, записанные выходы настоящего счёта (только чтение, сеть не нужна): регистрация раньше любого ряда и dev раньше full; все 42 пары K4 в реестре; контроль воспроизведения K3.S3k и K3.S3k1 ≤ 1e-9;
в рядах нет строк позже 31.12.2025; список пар пятискачковых ступеней — 24 на горизонт = PARY.csv плюс пара лага скачка 22; `--check` не пишет. Подложенная строка 2026 обязана уронить проверку."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.harj_k4 import k4_komanda as R, k4_pary as PA, k4_reg as reg, k4_spec as S

pytestmark = pytest.mark.skipif(not (S.DOCS / "FULL.csv").exists(), reason="круг 4 ещё не считался")


def test_registration_before_every_series_and_dev_before_full():
    rs = [r for r in reg.rows() if r["id"].startswith("K4.")]
    assert sum(r["kind"] == "reg" for r in rs) == 42 and sum(r["kind"] == "res" for r in rs) == 42
    t_reg = max(datetime.fromisoformat(r["time"]).timestamp() for r in rs if r["kind"] == "reg")
    first_dev = min(S.series_path(s, h, "dev").stat().st_mtime for s, h in S.PAIRS)
    first_full = min(S.series_path(s, h, "full").stat().st_mtime for s, h in S.PAIRS)
    assert t_reg <= first_dev and (S.DOCS / "DEV.csv").stat().st_mtime <= first_full, "регистрация → dev → DEV.csv → full"
    d = S.DOCS / "DEV.csv"
    assert hashlib.sha256(d.read_bytes()).hexdigest() == (S.DOCS / "DEV.sha256").read_text().strip()


def test_control_reproduces_k3_series():
    for name in ("KONTROL.json", "KONTROL_FULL.json"):
        c = json.loads((S.DOCS / name).read_text(encoding="utf-8"))
        vals = [v for x in c.values() for v in x.values()]
        assert len(vals) == 6 and all(v["ok"] and v["max_rel_f"] <= 1e-9 and v["rv_tp_equal"] for v in vals)


def check_no_2026(frames) -> None:
    for name, d in frames:
        assert pd.to_datetime(d["date"]).max() <= pd.Timestamp("2025-12-31"), f"{name}: строка прогноза позже 31.12.2025"


def test_no_forecast_rows_after_2025():
    frames = [(S.series_path(s, h, w).name, pd.read_parquet(S.series_path(s, h, w), columns=["date"])) for s, h in S.PAIRS for w in ("dev", "full")]
    check_no_2026(frames)
    bad = frames[0][1].copy()
    bad.loc[bad.index[-1], "date"] = pd.Timestamp("2026-01-12")
    with pytest.raises(AssertionError):
        check_no_2026([("подложенная", bad)])


def test_pary_5skachkov_is_pary_plus_lag22_pair():
    a, b = pd.read_csv(S.DEFEKT / "PARY.csv"), pd.read_csv(S.DEFEKT / PA.NAME)
    key = ["бумага", "дата_t", "горизонт"]
    assert b.groupby("горизонт").size().to_dict() == {1: 24, 5: 24, 22: 24} and a.groupby("горизонт").size().to_dict() == {1: 23, 5: 23, 22: 23}
    extra = b.merge(a[key], on=key, how="left", indicator=True).query("_merge == 'left_only'")
    assert len(extra) == 3 and set(extra["дата_t"]) == {"2015-02-19"} and set(extra["бумага"]) == {"IRAO"} and (extra["k"] == 22).all()
    m = a.merge(b, on=key, suffixes=("_a", "_b"))
    assert len(m) == 69 and (m["причина_a"] == m["причина_b"]).all() and (m["дата_цели_a"] == m["дата_цели_b"]).all(), "те же 69 пар с теми же причинами"


def test_check_is_green_and_does_not_write():
    files = sorted(p for p in S.DOCS.iterdir() if p.is_file()) + [reestr.REESTR]
    before = {p: p.stat().st_mtime_ns for p in files}
    assert R.main(["--check"]) == 0
    assert {p: p.stat().st_mtime_ns for p in files} == before
