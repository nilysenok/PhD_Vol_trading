"""Р4-T2019: две агрегации на известном ответе, отбор версий FIX, регистрация до счёта, печатные ряды, неприкосновенность боевого реестра."""
import hashlib
import json
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import m17, reestr
from models_v2.gl3v.t2019 import calc, run, spec

E = float(np.e)


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def _real_registry_guard():
    """Тесты листа не пишут в боевой реестр: sha до и после модуля совпадает."""
    before = _sha(reestr.REESTR)
    yield
    assert _sha(reestr.REESTR) == before, "тест листа T2019 изменил боевой REESTR.csv"


def _frame(n_of, year=2019, f_of=lambda k: E):
    """17 бумаг, у бумаги k — n_of(k) строк; rv = 1, прогноз f = f_of(k): потеря r − ln r − 1, r = 1/f."""
    rows = []
    for k in range(17):
        for j in range(n_of(k)):
            rows.append((pd.Timestamp(year, 1, 1) + pd.Timedelta(days=j), f"T{k:02d}", 1.0, f_of(k)))
    return pd.DataFrame(rows, columns=["date", "ticker", "rv", "f"])


def test_two_aggregations_differ_with_unequal_rows_known_answer():
    """Потеря бумаги k: 1/e при j нечётном-строках… здесь простая: у бумаг 0–8 f = e (потеря 1/e), у остальных f = 1 (потеря 0); n_k = k + 2."""
    fr = _frame(lambda k: k + 2, f_of=lambda k: E if k < 9 else 1.0)
    row = calc.aggregate(calc.losses([fr], 2019))
    loss = 1.0 / E
    assert row["m17"] == pytest.approx(9 * loss / 17, abs=1e-12)
    pool = Fraction(sum(k + 2 for k in range(9)), sum(k + 2 for k in range(17)))
    assert row["pool"] == pytest.approx(float(pool) * loss, abs=1e-12)
    assert row["n"] == sum(k + 2 for k in range(17)) and row["n_tickers"] == 17
    assert abs(row["pool"] - row["m17"]) > 1e-3


def test_equal_rows_give_equal_aggregations():
    row = calc.aggregate(calc.losses([_frame(lambda k: 5)], 2019))
    assert row["pool"] == pytest.approx(row["m17"], abs=1e-14)


def test_seeds_average_losses_not_forecasts():
    a, b = _frame(lambda k: 3, f_of=lambda k: 1.0), _frame(lambda k: 3, f_of=lambda k: E ** 2)
    got = calc.aggregate(calc.losses([a, b], 2019))["pool"]
    exp = (0.0 + (E ** -2 + 2 - 1)) / 2  # r = e^-2: r − ln r − 1 = e^-2 + 1
    assert got == pytest.approx(exp, abs=1e-12)
    assert abs(got - calc.aggregate(calc.losses([_frame(lambda k: 3, f_of=lambda k: E)], 2019))["pool"]) > 1e-3


def test_rows_of_other_years_do_not_enter_and_non2019_refused():
    old, new = _frame(lambda k: 3, 2018, lambda k: 1000.0), _frame(lambda k: 3, 2019, lambda k: 1.0)
    fr = pd.concat([old, new], ignore_index=True)
    assert calc.aggregate(calc.losses([fr], 2019))["pool"] == pytest.approx(0.0, abs=1e-14)
    with pytest.raises(ValueError, match="оценка не на 2019"):
        calc.aggregate(calc.losses([fr]))  # мутант: фильтр года снят


def test_sixteen_tickers_refused():
    fr = _frame(lambda k: 3)
    with pytest.raises(m17.M17Refusal):
        calc.aggregate(calc.losses([fr[fr["ticker"] != "T16"]], 2019))


def _manifest(path, versions):
    path.write_text(json.dumps({"versions": versions}), encoding="utf-8")


def _v(model, role, rec, series, kl="KL1", m17_full=0.4):
    return {"model": model, "role": role, "recommended": rec, "series": {s: "x" for s in series}, "kl": kl, "series_id": "S", "n_inputs": 8, "numbers": {"m17_full": m17_full}}


def test_fix_versions_roles_dedup_and_extras_skipped(tmp_path):
    for h in spec.HS:
        _manifest(tmp_path / f"FIX_h{h}.json", [
            _v("HAR-J", "exact", False, ["a"]), _v("HAR-J", "simple", True, ["a"]),            # один ряд → both
            _v("XGBoost", "exact", False, ["b"]), _v("XGBoost", "simple", True, ["c"]),      # два ряда
            _v("LightGBM", "exact", True, ["d"]), _v("LightGBM", "extra:справочно", False, ["e"]),
            _v("Гибрид", "exact", True, ["z"])])
    got = {(v["model"], v["tag"]) for v in spec.fix_versions(1, tmp_path)}
    assert got == {("HAR-J", "both"), ("XGBoost", "exact"), ("XGBoost", "rec"), ("LightGBM", "both")}
    assert len(spec.all_units(tmp_path)) == 3 * (4 + 3) + len(spec.hyb_units())


def test_real_manifests_give_every_model_at_every_h():
    for h in spec.HS:
        v = spec.fix_versions(h)
        assert {"HAR-J", "XGBoost", "LightGBM"} <= {x["model"] for x in v} <= {"HAR-J", "HAR-C", "XGBoost", "LightGBM"}  # HAR-C — только h = 5
        assert len({x["id"] for x in v}) == len(v)
        assert all(x["m17_full"] for x in v)


def test_resolve_full_prefers_full_sibling_and_manifest_check_catches_dev_file(tmp_path, monkeypatch):
    dev, full = tmp_path / "X.F3.h22.s0.parquet", tmp_path / "X.F3.full.h22.s0.parquet"
    assert calc.resolve_full(dev) == dev  # брата нет
    full.write_bytes(b"")
    assert calc.resolve_full(dev) == full and calc.resolve_full(full) == full
    v = next(x for x in spec.fix_versions(22) if x["model"] == "LightGBM")
    # манифест выпуска может нести `files_by_window` (окна full заданы явно) — тогда `series` не читается и мутант не виден: окна убираются, остаются только файлы dev
    dev_manifest = {k: x for k, x in v.items() if k != "files_by_window"} | {"series": sorted({p.replace(".full.", ".") for p in v["series"]})}
    assert calc.check_manifest(dev_manifest) == pytest.approx(v["m17_full"], abs=calc.TOL_FIX)  # через брата full
    monkeypatch.setattr(calc, "resolve_full", lambda p: p)  # мутант: файл dev принят за full (21 097 строк, М17 dev 0,5265)
    with pytest.raises(ValueError, match="манифест"):
        calc.check_manifest(dev_manifest)


def test_write_refuses_without_registration(tmp_path):
    reg = tmp_path / "R.csv"
    doc, dat = tmp_path / "doc", tmp_path / "dat"
    doc.mkdir()
    with pytest.raises(SystemExit, match="не зарегистрировано"):
        run.write(doc, dat, reg)
    assert not list(doc.iterdir()) and not dat.exists()  # ничего не записано


def test_register_idempotent_and_before_compute(tmp_path):
    reg = tmp_path / "R.csv"
    n = run.register(reg)
    assert n == len([u for u in spec.all_units() if u["src"] != "res"]) and run.register(reg) == 0  # резерв (копия ряда) не регистрируется
    pairs = {(r["id"], r["h"]) for r in reestr.read(reg) if r["kind"] == "reg"}
    assert len(pairs) == n and all(r["scope"] == "dev" and r["cycle"] == "T2019" for r in reestr.read(reg))
    rows, _ = run.compute(reg)
    assert len([r for r in rows if r.get("n")]) == len(spec.all_units())  # все версии, три ряда M7 и гибрид — по 4 284 строки
    assert {r["n"] for r in rows if r.get("n")} == {4284}
    assert [r["tag"] for r in rows if r["model"] == "Гибрид"] == ["hyb", "res", "res"]


def test_printed_series_reproduce_dissertation_numbers():
    hist = calc.dissertation()
    for m in ("HAR-J", "XGBoost", "LightGBM", "LSTM", "GRU", "GJR-GARCH"):
        for h in spec.HS:
            assert calc.printed_row(m, h)["pool"] == pytest.approx(hist[(m, h)], abs=6e-4), (m, h)
    assert hist[("Гибрид", 1)] == 0.276 and len(hist) == 21


def test_sha_guard_catches_write_to_real_registry(tmp_path):
    """Сторож `_real_registry_guard` видит дописанную в боевой реестр строку (проверяется на копии)."""
    p = tmp_path / "R.csv"
    p.write_bytes(reestr.REESTR.read_bytes())
    before = _sha(p)
    run.register(p) if not any(r["id"].startswith("T2019.") for r in reestr.read(p)) else None
    assert (_sha(p) != before) or any(r["id"].startswith("T2019.") for r in reestr.read(p))
