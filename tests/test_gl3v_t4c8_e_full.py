"""K8-6 (Р6-ARH8, автор кодера): full цикла 8 — считается только для принятого на dev, регистрация до счёта (`reg_full`), новые файлы без перезаписи, dev-часть full = ряду F единицы dev побитно.
Единицы dev и реестр — в tmp_path (синтетическая единица с нужным `f_name`); входы full (PIN sha) читаются реальные, только на чтение. Боевой реестр не пишется."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c8 import reg, reg_full as RFG, rep_full, run_full as RF, run_io as IO


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    real, rec = reestr.register, reestr.record

    def guard(fn, pos):
        def wrapped(*a, **k):
            path = k.get("path", a[pos] if len(a) > pos else reestr.REESTR)
            if Path(path).resolve() == Path(reestr.REESTR).resolve():
                raise AssertionError("тест пишет в боевой реестр")
            return fn(*a, **k)
        return wrapped

    monkeypatch.setattr(reestr, "register", guard(real, 7))
    monkeypatch.setattr(reestr, "record", guard(rec, 2))


def unit_dir(tmp_path: Path, h: int, f_name: str) -> Path:
    """Синтетическая единица dev (минимум полей для digest) с итогом `f_name`."""
    key = pd.DataFrame({"date": pd.to_datetime(["2020-01-03", "2020-01-06"]), "ticker": ["A", "A"], "y": [1.0, 2.0], "tp": pd.to_datetime(["2020-01-06", "2020-01-07"])})
    u = dict(h=h, key=key, series={"B0": np.array([-1.0, -2.0]), "F": np.array([-1.0, -2.0])}, cores={}, col={}, f_name=f_name, rfit={}, c2=None, s2=False)
    d = tmp_path / "out"
    d.mkdir(exist_ok=True)
    with open(IO.unit_path(h, d), "wb") as f:
        pickle.dump({"u": u, "digest": IO.digest(u)}, f)
    return d


def reg_rows(path: Path) -> list:
    return [r for r in reestr.read(path) if r["id"].startswith("T4C8")]


# ---------- full не считается для непринятых ----------
@pytest.mark.parametrize("h", [1, 5, 22])
def test_not_accepted_gets_no_pair_no_file_no_result(tmp_path, h):
    out, path = unit_dir(tmp_path, h, "B0"), tmp_path / "REESTR.csv"
    with pytest.raises(RF.NotAccepted):
        RF.accepted(h, out)
    with pytest.raises(RF.NotAccepted):
        RFG.register(h, path, out)
    with pytest.raises(RF.NotAccepted):
        RF.calc(h, path, out)
    assert reg_rows(path) == [] and not RF.full_path(h, out).exists()


def test_other_accepted_step_is_refused_not_silently_computed(tmp_path):
    """Принята не пул без параметров (HH, HHi, P22, ANC-L…): код full для неё не пишется — отказ, а не молчаливая подмена формулой пула."""
    for h, f in ((1, "HH"), (1, "HHi"), (5, "ANC-L"), (22, "P22"), (22, "HK22")):
        sub = tmp_path / f"{h}{f}"
        sub.mkdir()
        with pytest.raises(RF.NotAccepted):
            RF.accepted(h, unit_dir(sub, h, f))


def test_real_units_accepted_names_match_recipe():
    assert {h: RF.accepted(h) for h in (1, 5, 22)} == RF.RECIPE


def test_report_for_not_accepted_says_full_not_computed(tmp_path):
    out = unit_dir(tmp_path, 5, "B0")
    assert rep_full.series_of(5, out) is None
    txt = "\n".join(rep_full.md_h(5, None, None, None))
    assert "full не считался" in txt and "резерв" in txt


# ---------- регистрация до счёта ----------
def test_calc_without_registration_refused_before_any_write(tmp_path):
    out, path = unit_dir(tmp_path, 22, "M22"), tmp_path / "REESTR.csv"
    with pytest.raises(RFG.NotRegistered):
        RF.calc(22, path, out)
    assert not RF.full_path(22, out).exists() and not path.exists()


def test_register_then_guard_ok_duplicate_and_changed_unit_refused(tmp_path):
    out, path = unit_dir(tmp_path, 22, "M22"), tmp_path / "REESTR.csv"
    assert RFG.register(22, path, out) == "T4C8H22.F.full"
    rows = reg_rows(path)
    assert len(rows) == 1 and rows[0]["scope"] == "full" and rows[0]["h"] == "22" and rows[0]["code_sha"] == reg.code_sha()
    RFG.guard(22, path, out)
    with pytest.raises(reestr.RegistryError):
        RFG.register(22, path, out)
    reestr.record("T4C8H22.F.full", 1.0, path, h=22)
    with pytest.raises(RFG.NotRegistered):
        RFG.guard(22, path, out)                                                        # результат уже записан: повторный счёт отказан
    (tmp_path / "x").mkdir()
    u2 = unit_dir(tmp_path / "x", 22, "M22")
    p2 = IO.unit_path(22, u2)
    obj = pickle.loads(p2.read_bytes())
    obj["u"]["series"]["F"] = np.array([-1.0, -3.0])
    obj["digest"] = IO.digest(obj["u"])
    p2.write_bytes(pickle.dumps(obj))
    with pytest.raises(RFG.NotRegistered):
        RFG.guard(22, tmp_path / "REESTR2.csv", u2)                                      # нет регистрации
    RFG.register(22, tmp_path / "REESTR3.csv", out)
    with pytest.raises(RFG.NotRegistered):
        RFG.guard(22, tmp_path / "REESTR3.csv", u2)                                      # единица dev иная — params_sha не сходится


def test_registration_does_not_change_dev_code_sha_and_n_dev():
    """Файлы full-листа (`run_full`, `reg_full`, `rep_full`, `rep`) в `code_sha` не входят; N dev цикла — 72, full-пары в него не входят."""
    names = {p.name for p in reg.code_files()}
    assert not names & {"run_full.py", "reg_full.py", "rep.py", "rep_full.py", "rep_dec.py", "rep_tab.py"}
    from models_v2.gl3v.t4c8 import rep_tab as T
    assert T.n_dev()["всего"] == 72


# ---------- запись: новый файл, иное содержимое — отказ ----------
def test_write_series_new_same_and_different(tmp_path):
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-03"]), "ticker": ["A"], "tp": pd.to_datetime(["2020-01-06"]), "y": [1.0], "lnf": [-0.5]})
    p, meta = tmp_path / "T4C8H1.F.full_h1.parquet", dict(id="T4C8H1.F.full", code_sha="c")
    assert RF.write_series(p, df, meta) == "записан"
    b = hashlib.sha256(p.read_bytes()).hexdigest()
    assert RF.write_series(p, df, meta) == "уже записан, содержимое то же"
    with pytest.raises(FileExistsError):
        RF.write_series(p, df.assign(lnf=[-0.6]), meta)
    with pytest.raises(FileExistsError):
        RF.write_series(p, df, dict(meta, code_sha="d"))
    assert hashlib.sha256(p.read_bytes()).hexdigest() == b


def test_full_files_are_new_names_not_archives():
    assert all(RF.full_path(h).name == f"T4C8H{h}.F.full_h{h}.parquet" for h in (1, 5, 22))
    assert all(RF.full_path(h).name not in RF.PIN_FULL for h in (1, 5, 22))


def test_pin_mismatch_refused(tmp_path):
    (tmp_path / "T4C5H1.full_in_h1.pkl").write_bytes(b"x")
    with pytest.raises(RF.I.NotFrozen):
        RF.pinned("T4C5H1.full_in_h1.pkl", tmp_path)


# ---------- реальные ряды full ----------
@pytest.mark.parametrize("h", [1, 5, 22])
def test_real_full_file_equals_fresh_build_and_dev_part_bitwise(h):
    df, meta = RF.read_series(h)
    fresh = RF.build(h)
    assert meta["id"] == RF.pair_id(h) and len(df) == len(fresh) == 39488
    assert np.array_equal(df["lnf"].to_numpy().view(np.int64), fresh["lnf"].to_numpy().view(np.int64))
    assert RF.check_dev_part(h, df) == []
    mutant = df.assign(lnf=np.where(df["date"] == df["date"].iloc[0], df["lnf"] + 1e-9, df["lnf"]))
    assert RF.check_dev_part(h, mutant) != []                                          # подмена одной даты в dev-части ловится


def test_real_h1_lin_file_guard_and_pool_formula():
    assert RF.lin_guard() == []
    key, c = RF.components(1)
    assert np.array_equal(RF.build(1)["lnf"].to_numpy(), 0.5 * c["lb0"] + 0.5 * c["llin"])


def test_real_pair_registered_before_result_with_current_sha():
    rows = [r for r in reestr.read() if r["id"].startswith("T4C8H") and r["id"].endswith(".F.full")]
    assert {(r["id"], r["kind"]) for r in rows} == {(f"T4C8H{h}.F.full", k) for h in (1, 5, 22) for k in ("reg", "res")}
    pos = {(r["id"], r["kind"]): i for i, r in enumerate(reestr.read()) if r["id"].endswith(".F.full")}
    assert all(pos[(f"T4C8H{h}.F.full", "reg")] < pos[(f"T4C8H{h}.F.full", "res")] for h in (1, 5, 22))
    for h in (1, 5, 22):
        r = next(x for x in rows if x["id"] == f"T4C8H{h}.F.full" and x["kind"] == "reg")
        assert r["code_sha"] == reg.code_sha() and r["params_sha"] == RFG.params_sha(h)
