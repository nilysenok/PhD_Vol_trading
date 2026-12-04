"""HARJ-K5, записанные выходы настоящего счёта (только чтение, сеть не нужна): регистрация раньше любого ряда и dev раньше full; все 36 пар K5 в реестре; контроль воспроизведения четырёх рядов окна 4 года круга 4 ≤ 1e-9;
в рядах нет строк позже 31.12.2025; числа STUPENI.csv равны пересчёту из рядов; числа прежних клеток совпадают с `K4/STUPENI.csv`; A и выбор — независимый пересчёт по карточке; `--check` не пишет."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.harj_k4 import k4_spec as S4
from models_v2.gl3v.harj_k5 import k5_komanda as R, k5_reg as reg, k5_spec as S

pytestmark = pytest.mark.skipif(not (S.DOCS / "REZULTAT.md").exists(), reason="круг 5 ещё не считался")


def m17(path, window: str) -> float:
    d = pd.read_parquet(path)
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"].dt.year.isin(S.DEV_YEARS if window == "dev" else S.FULL_YEARS) & (d["rv"] > 0)]
    if window == "dev":
        d = d[pd.to_datetime(d["tp"]) <= pd.Timestamp("2021-12-31")]
    r = d["rv"] / d["f"]
    return float((r - np.log(r) - 1).groupby(d["ticker"]).mean().mean())


def test_registration_before_every_series_and_dev_before_full():
    pairs = {(s.id, str(h)) for s, h in S.PAIRS}  # ровно пары цикла круга 5 (не по префиксу: K5.k1-N-W6.T2019 — позднейший отдельный прогон)
    assert len(pairs) == 36 and len({i for i, _ in pairs}) == 12
    rs = [r for r in reg.rows() if (r["id"], r["h"]) in pairs]
    assert sum(r["kind"] == "reg" for r in rs) == 36 and sum(r["kind"] == "res" for r in rs) == 36
    t_reg = max(datetime.fromisoformat(r["time"]).timestamp() for r in rs if r["kind"] == "reg")
    first_dev = min(S.series_path(s, h, "dev").stat().st_mtime for s, h in S.PAIRS)
    first_full = min(S.series_path(s, h, "full").stat().st_mtime for s, h in S.PAIRS)
    assert t_reg <= first_dev and (S.DOCS / "DEV.csv").stat().st_mtime <= first_full, "регистрация → dev → DEV.csv → full"
    d = S.DOCS / "DEV.csv"
    assert hashlib.sha256(d.read_bytes()).hexdigest() == (S.DOCS / "DEV.sha256").read_text().strip()


def test_control_reproduces_k4_series():
    for name in ("KONTROL.json", "KONTROL_FULL.json"):
        c = json.loads((S.DOCS / name).read_text(encoding="utf-8"))
        vals = [v for x in c.values() for v in x.values()]
        assert len(vals) == 12 and all(v["ok"] and v["max_rel_f"] <= 1e-9 and v["rv_tp_equal"] for v in vals)


def test_no_forecast_rows_after_2025():
    for s, h in S.PAIRS:
        for w in ("dev", "full"):
            assert pd.to_datetime(pd.read_parquet(S.series_path(s, h, w), columns=["date"])["date"]).max() <= pd.Timestamp("2025-12-31")


def test_stupeni_equals_recomputation_and_prior_cells_equal_k4_table():
    st = pd.read_csv(S.DOCS / "STUPENI.csv", comment="#").set_index("id")
    st4 = pd.read_csv(S4.DOCS / "STUPENI.csv", comment="#").set_index("id")
    assert len(st) == 39
    for s in S.NEW:
        for h in S.HORIZONS:
            assert abs(st.loc[s.id, f"h{h}_М17_dev"] - m17(S.series_path(s, h, "dev"), "dev")) < 5e-7 and abs(st.loc[s.id, f"h{h}_М17_full"] - m17(S.series_path(s, h, "full"), "full")) < 5e-7
    for s in S.PRIOR:
        for h in S.HORIZONS:
            assert all(abs(st.loc[s.id, f"h{h}_М17_{w}"] - st4.loc[s.id, f"h{h}_М17_{w}"]) < 5e-7 for w in ("dev", "full"))


def test_A_and_choice_equal_independent_card_rule():
    st = pd.read_csv(S.DOCS / "STUPENI.csv", comment="#").set_index("id")
    cells = {s.id: s for s in S.LATTICE}
    full, dev = {}, {}
    for sid, s in cells.items():  # полная точность: ряды (новые) и таблицы круга 4 (прежние)
        for h in S.HORIZONS:
            full[sid, h], dev[sid, h] = (m17(S.series_path(s, h, "full"), "full"), m17(S.series_path(s, h, "dev"), "dev")) if S.series_path(s, h, "full").exists() else (np.nan, np.nan)
    A = [i for i in cells if all(S.CORRIDOR[h][0] <= full[i, h] <= S.CORRIDOR[h][1] for h in S.HORIZONS)]
    assert sorted(A) == sorted(st.index[st["в_коридоре_на_всех_трёх"] == "да"])
    if A:
        want = min(A, key=lambda i: (round(sum(dev[i, h] / S.TARGET[h] for h in S.HORIZONS), 12), *S.tie(cells[i])))
        assert list(st.index[st["выбрана"] == "единая"]) == [want]


def test_check_is_green_and_does_not_write():
    files = sorted(p for p in S.DOCS.iterdir() if p.is_file()) + [reestr.REESTR]
    before = {p: p.stat().st_mtime_ns for p in files}
    assert R.main(["--check"]) == 0
    assert {p: p.stat().st_mtime_ns for p in files} == before
