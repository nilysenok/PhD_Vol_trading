"""Р3-T4H: цикл 2 гибрида на h1 и h22 — каналы КЛ0 / КЛ1 по манифесту, окно dev по t⁺, ворота старта, регистрация, h5 побитно прежний.

Реальные ряды только читаются; запись — в tmp; мутанты — копии модулей в scratchpad (`gl3v_t4c2_helpers.mutant`).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from gl3v_t4c2_helpers import mutant, real

hchan, hreg, hrun, chan, reg = real("hchan"), real("hreg"), real("hrun"), real("chan"), real("reg")
from models_v2.gl3v.common import reestr  # noqa: E402


def test_ids_25_unique_separate_per_h_and_prefix_disjoint_from_h5():
    a, b = hreg.ids(1), hreg.ids(22)
    assert len(a) == len(b) == 25 and len(set(a)) == 25
    assert not set(a) & set(b) and not set(a + b) & set(reg.ids())
    assert all(i.startswith("T4C2H1.") for i in a) and all(i.startswith("T4C2H22.") for i in b)
    assert not any(i.startswith("T4C2.") for i in a + b)  # n_registered h5 ищет префикс `T4C2.`


def test_no_manifest_refuses_not_frozen(tmp_path):
    with pytest.raises(chan.NotFrozen):
        hchan.load_manifest(1, tmp_path / "нет.json")


@pytest.mark.parametrize("h", [1, 22])
def test_manifest_sha_mismatch_refuses(h, tmp_path):
    m = json.loads(hchan.manifest_path(h).read_text(encoding="utf-8"))
    p = tmp_path / "m.json"
    hchan.load_manifest(h)  # честный — проходит
    e = m["channels"]["L"]["files"]["dev"]
    k = next(iter(e))
    e[k] = "0" * 64
    p.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(chan.NotFrozen):
        hchan.load_manifest(h, p)


def test_manifest_matches_fix_numbers_and_roles():
    for h in (1, 22):
        m = json.loads(hchan.manifest_path(h).read_text(encoding="utf-8"))
        fix = json.loads(hchan.fix_path(h).read_text(encoding="utf-8"))
        assert m["commit"] == fix["commit"] and list(m["channels"]) == ["H", "X", "L"]
        want = {x["series_id"] for x in fix["versions"] if x["recommended"]}
        assert {e["series_id"] for e in m["channels"].values()} <= want
    k = lambda h: {r: (e["kind"], e["variant"]) for r, e in json.loads(hchan.manifest_path(h).read_text(encoding="utf-8"))["channels"].items()}  # noqa: E731
    assert k(1) == {"H": ("kal", "KL1"), "X": ("kal", "KL1"), "L": ("raw", "KL0")}
    assert k(22) == {r: ("raw", "KL0") for r in "HXL"}


def test_raw_dev_window_by_tp_and_kl0_not_recalibrated():
    d = hchan.read_channel(22, "L")
    assert d.attrs["kal"] == "KL0" and d["tp"].max() <= chan.DEV_END
    full = pd.read_parquet(hchan.ROOT / hchan.SPEC[22]["L"][4][0])
    full["date"] = pd.to_datetime(full["date"])
    x = d.merge(full[["date", "ticker", "f"]], on=["date", "ticker"])
    np.testing.assert_array_equal(x["lf"].to_numpy(), np.log(x["f"].to_numpy()))  # КЛ0: ln прогноза как в файле, множителя нет
    late = full[(full["date"] <= chan.DEV_END)]
    assert len(late) > len(d)  # строки с date ≤ 2021, но t⁺ в 2022, в dev не входят


def test_mutation_window_by_date_instead_of_tp_is_caught():
    mut = mutant("hchan", ('keep = (m[f"tp{h}"] <= chan.DEV_END).to_numpy()', 'keep = (m["date"] <= chan.DEV_END).to_numpy()'), tag="hh_window_date")
    assert hchan._raw_dev(22, "L")["tp"].max() <= chan.DEV_END
    assert mut._raw_dev(22, "L")["tp"].max() > chan.DEV_END  # мутант выходит за dev: условие теста окна выше его ловит


@pytest.mark.parametrize("h", [1, 22])
def test_frame_aligned_17_tickers_inside_dev(h):
    fr = hchan.frame(h)
    assert fr["ticker"].nunique() == 17 and fr["tp"].max() <= chan.DEV_END and (fr["y"] > 0).all()
    assert fr.attrs["n_seeds"]["X"] == 3


def test_gate_refuses_without_registration_and_without_fix(tmp_path):
    empty = tmp_path / "r.csv"
    with pytest.raises(chan.NotFrozen):
        hrun.gate(1, empty)  # манифест есть, регистрации нет
    mut = mutant("hrun", ("    if miss:\n", "    if False:\n"), tag="hh_gate_no_reg")
    mut.gate(1, empty)  # мутант пропускает без регистрации — проверка выше его ловит


def test_dry_register_writes_nothing_and_double_write_refused(tmp_path):
    p = tmp_path / "REESTR.csv"
    lines = reestr.REESTR.read_text(encoding="utf-8").splitlines(keepends=True)
    p.write_text("".join(x for x in lines if "T4C2H1." not in x), encoding="utf-8")  # копия реестра без регистрации h1 (боевой реестр не трогаем)
    before = p.read_bytes()
    assert len(hreg.register(1, p, dry=True)) == 25 and p.read_bytes() == before
    hreg.register(1, p, dry=False)
    assert len([r for r in reestr.read(p) if r["id"].startswith("T4C2H1.")]) == 25
    with pytest.raises(reestr.RegistryError):
        hreg.register(1, p, dry=False)


hrep = real("hrep")


def test_report_check_green_and_h5_report_green():
    hrep.main(["--check"])
    real("rep").main(["--check"])  # h5 побитно как раньше


def test_full_h1_has_no_f_row_when_chain_nonempty_and_h22_f_equals_b0():
    t1, t22 = hrep.tables(1), hrep.tables(22)
    assert t1["unit"]["chain"] and "F" not in set(t1["full"]["series"]) and t1["stats"].empty
    assert not t22["unit"]["chain"] and t22["stats"].set_index("base").loc[t22["unit"]["b0"], "same_series"]
    assert set(t22["full"]["series"]) == {"F", "H", "X", "L"}


def test_full_numbers_equal_fix_and_substitution_refused():
    L = hrep.full_losses(22)
    m = hrep.M17.m17(hrep.M17.per_ticker(L, list("HXL"), hrep.YEARS))
    hrep.check_fix(22, m)
    m2 = m.copy()
    m2["X"] += 0.001
    with pytest.raises(SystemExit):
        hrep.check_fix(22, m2)


def test_h5_code_and_registration_untouched():
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith("T4C2.")]
    assert len(rows) == 25 and {r["code_sha"] for r in rows} == {reg.code_sha()}
