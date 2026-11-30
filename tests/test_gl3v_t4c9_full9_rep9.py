"""Р7-K9, K9-5: full цикла 9 — регистрация до счёта, сторож, запись новых файлов, сверка dev-части, `--check` отчётов только читает (О13). Реестр и каталог — в tmp_path; боевые файлы читаются на чтение."""
from __future__ import annotations

import hashlib
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c9 import full9 as F9, io9 as IO, rep9, repf9
from tests.gl3v_t4c9_helpers import no_real_registry_writes  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")


@pytest.fixture
def sandbox(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for h in (5, 22):
        shutil.copy(IO.unit_path(h), out / IO.unit_path(h).name)
    return tmp_path / "REESTR.csv", out


def test_unaccepted_or_parametric_h_refused_before_any_write(sandbox):
    path, out = sandbox
    with pytest.raises(F9.NotAccepted):
        F9.register(1, path, out)                                              # h1: на dev ничего не принято
    assert not path.exists()
    assert F9.register(5, path, out, dry=True) == ["T4C9H5.F.full", "T4C9H5.C2k.full"] and not path.exists()


def test_register_then_guard_and_double_register(sandbox):
    path, out = sandbox
    with pytest.raises(F9.NotRegistered):
        F9.guard(5, path, out)                                                 # не зарегистрировано до расчёта
    F9.register(5, path, out)
    F9.guard(5, path, out)
    assert [r["scope"] for r in reestr.read(path)] == ["full", "full"]
    with pytest.raises(reestr.RegistryError):
        F9.register(5, path, out)
    reestr.record("T4C9H5.F.full", 0.1, path, h=5)
    with pytest.raises(F9.NotRegistered):
        F9.guard(5, path, out)                                                 # результат уже записан: повторный счёт отказан


def test_calc_end_to_end_writes_new_files_records_results_and_refuses_overwrite(sandbox):
    path, out = sandbox
    F9.register(22, path, out)
    df = F9.calc(22, path, out, log=lambda *_: None)
    assert F9.full_path(22, out).exists() and F9.c2_path(22, out).exists() and len(df) == 39488
    res = {r["id"]: r for r in reestr.read(path) if r["kind"] == "res"}
    assert set(res) == {"T4C9H22.F.full", "T4C9H22.C2k.full"}
    back, meta = F9.read_series(22, out)
    assert meta["id"] == "T4C9H22.F.full" and np.array_equal(back["lnf"].to_numpy().view(np.int64), df["lnf"].to_numpy().view(np.int64))
    c2 = F9.read_c2(22, out)
    assert c2["n"] == 99 and c2["block"] == 22 and c2["p"] == pytest.approx((1 + c2["n_le"]) / 100)
    with pytest.raises(F9.NotRegistered):
        F9.calc(22, path, out, log=lambda *_: None)                           # повтор отказан
    other = df.assign(lnf=df["lnf"] + 1e-9)
    with pytest.raises(FileExistsError):
        F9.write_series(F9.full_path(22, out), other, F9.meta_now(22))        # перезапись иным содержимым отказана
    assert F9.write_series(F9.full_path(22, out), df, F9.meta_now(22)).startswith("уже записан")


def test_dev_part_equals_unit_bitwise_and_mutant_shift_is_caught(sandbox):
    path, out = sandbox
    fr, df = F9.dry_run(5, out)
    assert F9.check_dev_part(5, df, out) == []
    bad = df.assign(lnf=df["lnf"] + 1e-12 * (df["date"] < pd.Timestamp("2022-01-01")))
    assert F9.check_dev_part(5, bad, out)                                      # даже сдвиг 1e-12 в dev-части — расхождение
    assert fr["n_in"] == 39484 and len(df) == 39488                           # 4 строки без входа: F ≡ базе


def test_full_series_use_hh_of_same_date_h5_and_p5_of_same_date_h22():
    for h, col in ((5, "hh"), (22, "p5")):
        fr = F9.frame(h)
        df = F9.build(h, fr)
        assert np.allclose(df["lnf"], (2 * fr["b0"] + fr[col]) / 3, atol=1e-15, rtol=0)
        assert (fr["key"]["tp"] < pd.Timestamp("2026-03-02")).all() and fr["key"]["date"].dt.year.max() <= 2025


def digest_dir(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir()) if p.is_file() and p.name.startswith("C9_")}


def test_rep9_check_reads_only_and_is_green_o13():
    before = digest_dir(rep9.DOC)
    assert before and "C9_DEV.md" in before and "C9_FULL.md" in before
    rep9.main(["--check"])
    assert digest_dir(rep9.DOC) == before


def test_rep9_check_catches_substituted_number(tmp_path):
    out = rep9.outputs()
    bad = {**out, "C9_DEV.md": out["C9_DEV.md"].replace("0.3609", "0.3509", 1)}
    for n, s in out.items():
        (tmp_path / n).write_text(s, encoding="utf-8")
    assert rep9.sync(out, True, tmp_path) == [] and rep9.sync(bad, True, tmp_path) == ["C9_DEV.md"]


def test_rep9_write_refuses_overwrite_with_other_content(tmp_path):
    out = rep9.outputs()
    assert rep9.sync(out, False, tmp_path) == [] and rep9.sync({**out, "C9_R1.csv": out["C9_R1.csv"] + "x"}, False, tmp_path) == ["C9_R1.csv"]
    assert (tmp_path / "C9_R1.csv").read_text(encoding="utf-8") == out["C9_R1.csv"]


def test_n_cycle_counts_own_rows_not_registry_tail(tmp_path):
    p = tmp_path / "R.csv"
    for i in range(3):
        reestr.register(f"T4C9H1.X{i}", "T4", "C9", "dev", "c", "p", "", p, h=1)
    reestr.register("T9.Z", "T9", "C1", "dev", "c", "p", "", p, h=1)
    a = rep9.n_cycle(p)
    reestr.register("T9.Z2", "T9", "C2", "dev", "c", "p", "", p, h=1)
    assert a["всего"] == 3 and rep9.n_cycle(p) == a                            # хвост реестра N программы цикла не меняет


def test_stat_family_m_is_9():
    assert repf9.M_FAMILY == 9 and repf9.MODELS == ("HAR-J", "XGBoost", "LightGBM") and repf9.PART == (2022, 2023, 2024, 2025)
