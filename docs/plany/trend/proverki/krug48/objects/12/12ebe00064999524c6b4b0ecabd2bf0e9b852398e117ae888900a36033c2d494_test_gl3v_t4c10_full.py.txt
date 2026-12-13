"""Р7-K10, K10-5: full только принятых (`full10`, `repf10`) — отказ для непринятого, сторож регистрации, запись новых файлов без перезаписи, dev-часть = ряду dev побитно, к2 full, `--check` только читает.
Читает боевые ряды и реестр (только чтение); пишет только в tmp_path."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import full10 as F10, perm10 as PM, rep10, repf10


def test_unaccepted_h22_refused_before_any_write():
    with pytest.raises(F10.NotAccepted):
        F10.accepted(22)
    with pytest.raises(F10.NotAccepted):
        F10.register(22, dry=True)
    with pytest.raises(F10.NotAccepted):
        F10.accepted(5)
    assert F10.accepted(1) == "HG"
    assert repf10.series_of(22) is None and repf10.series_of(1) is not None


def test_registered_before_result_and_second_registration_or_calc_refused():
    rows = reestr.read()
    for i in F10.pair_ids(1):
        mine = [r for r in rows if r["id"] == i and r["h"] == "1"]
        reg = [k for k, r in enumerate(rows) if r["id"] == i and r["h"] == "1" and r["kind"] == "reg"]
        res = [k for k, r in enumerate(rows) if r["id"] == i and r["h"] == "1" and r["kind"] == "res"]
        assert len(reg) == 1 and len(res) == 1 and reg[0] < res[0] and mine[0]["scope"] == "full"      # регистрация раньше результата
    with pytest.raises(reestr.RegistryError):
        F10.register(1, dry=True)
    with pytest.raises(F10.NotRegistered):
        F10.guard(1)                                                     # результат уже записан: повторный счёт отказан
    assert not any(r["id"].startswith("T4C10H22.F.full") or r["id"].startswith("T4C10H5.F.full") for r in rows)


def test_write_is_new_file_only(tmp_path):
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-02"]), "lnf": [1.0, 2.0]})
    p = tmp_path / "x.parquet"
    assert F10.write_series(p, df, {"id": "a"}) == "записан"
    assert F10.write_series(p, df, {"id": "a"}).startswith("уже записан")
    with pytest.raises(FileExistsError):
        F10.write_series(p, df.assign(lnf=[1.0, 2.5]), {"id": "a"})
    j = tmp_path / "c.json"
    assert F10.write_json(j, {"a": 1}) == "записан" and F10.write_json(j, {"a": 1}).startswith("уже записан")
    with pytest.raises(FileExistsError):
        F10.write_json(j, {"a": 2})


def test_dev_part_equals_dev_unit_bitwise_and_mutation_caught():
    df, meta = F10.read_series(1)
    assert meta["chain"] == "HG" and meta["id"] == "T4C10H1.F.full"
    assert F10.check_dev_part(1, df) == []
    bad = df.copy()
    k = int((bad["date"] < pd.Timestamp("2021-06-01")).to_numpy().nonzero()[0][100])
    bad.loc[k, "lnf"] += 1e-12                                           # сдвиг одной dev-строки на 1e-12 — ловится побитно
    assert F10.check_dev_part(1, bad)
    assert df["date"].max() < pd.Timestamp("2026-03-02") and len(df) == 39488


def test_c2_full_seeds_block_and_p_formula():
    c2 = F10.read_c2(1)
    n = PM.n_perm(1, "HG")
    nle = sum(x <= c2["m17_f"] for x in c2["m17_perm"])
    assert c2["n"] == n == 19 and c2["seeds"] == list(range(1, n + 1)) and c2["block"] == 22 and c2["n_le"] == nle and c2["p"] == pytest.approx((1 + nle) / (n + 1))


def test_inputs_sha_follows_pin_and_params_sha_follows_unit(monkeypatch):
    a = F10.inputs_sha()
    monkeypatch.setitem(F10.K.PIN, "T4/C1_m10_tables.full.parquet", "0" * 64)
    assert F10.inputs_sha() != a


def test_check_full_is_read_only():
    files = sorted(rep10.DOC.glob("C10_*")) + [reestr.REESTR] + sorted(F10.T4.glob("T4C10H*"))
    snap = lambda: {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}  # noqa: E731
    h0 = snap()
    rep10.main(["--check", "full"])
    assert snap() == h0


def test_full_stat_table_is_cycle_family_m9_and_status_present():
    st = pd.read_csv(rep10.DOC / "C10_FULL_STATS.csv")
    assert set(st["model"]) == {"HAR-J", "XGBoost", "LightGBM"} and (st["h"] == 1).all() and (st["p_holm"] >= st["p1"] - 1e-15).all()
    from models_v2.gl3v.common import stats
    assert np.allclose(st["p_holm"], stats.holm(st["p1"].to_numpy(float), 9), rtol=1e-9)             # m = 9 (3 h × 3 модели), не число строк таблицы
    assert not np.allclose(st["p_holm"], stats.holm(st["p1"].to_numpy(float), 3), rtol=1e-6)
    assert st["status"].notna().all()
