"""HARJ-K3, T8 и выходы: регистрация до счёта (реестр во временном файле, боевой не трогается), DEV.csv записан раньше первого full, отказ без записи, числа выходов равны пересчёту из рядов, `--check` ничего не пишет.
Панель — синтетика (17 бумаг, дефект IRAO 2015); сети и реальных данных нет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_komanda as R, k3_kontrol as KC, k3_reg as reg, k3_spec as S, k3_vyhody as O
from tests.test_gl3v_harj_k3_kit import PKG, killed, load_mutant, prep, raw_panel

RAW = raw_panel(seed=7, defect=("IRAO", "2015-01-20"))


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    monkeypatch.setattr(S, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(S, "inputs_sha", lambda: "i" * 64)
    monkeypatch.setattr(D, "load_panel", lambda scope, fill=None: prep(RAW, scope))
    monkeypatch.setattr(KC, "run", lambda h, w: {"x": {"ok": True, "max_rel_f": 0.0}})
    return tmp_path


def snapshot(root) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def must_exit(fn, text: str) -> None:
    """Отказ именно по существу: SystemExit с названным текстом; иначе — AssertionError (не отказал или отказал по другой причине)."""
    try:
        fn()
    except SystemExit as e:
        assert text in str(e), f"отказ по другой причине: {e}"
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"другой отказ {e!r}")
    raise AssertionError("не отказал")


def check_before_register(mod_run) -> None:
    must_exit(lambda: mod_run.compute(S.BY_N["S1"], 1, "dev", prep(RAW, "dev")), "не зарегистрированы")
    assert not S.OUT.exists() or not list(S.OUT.glob("*.parquet"))


def check_full_before_dev(mod_run) -> None:
    must_exit(mod_run.cmd_full, "до записи таблицы dev")


def test_t8_no_calculation_before_registration(env):
    check_before_register(R)
    assert not reg.rows()
    for cmd in (R.cmd_dev, R.cmd_scan, R.cmd_full):
        with pytest.raises(SystemExit):
            cmd()
    assert not any(p.suffix == ".parquet" for p in env.rglob("*"))


def test_t8_register_42_pairs_once(env):
    ids = R.cmd_register()
    assert len(ids) == 42 and len(reg.rows()) == 42 and len({(r["id"], r["h"]) for r in reg.rows()}) == 42
    assert {r["scope"] for r in reg.rows()} == {"dev"} and all(r["cycle"] == "K3" and r["team"] == "HARJ" for r in reg.rows())
    before = snapshot(env)
    with pytest.raises(SystemExit):
        R.cmd_register()
    assert snapshot(env) == before  # отказ — без записи


def test_t8_full_needs_written_dev_table(env):
    R.cmd_register()
    check_full_before_dev(R)
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "DEV.csv").write_text("id,h\n", encoding="utf-8")
    must_exit(R.cmd_full, "до записи таблицы dev")  # sha256 не записан
    (S.DOCS / "DEV.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    must_exit(R.cmd_full, "изменён после записи")


def test_t8_mutants(env):
    m = load_mutant(f"{PKG}.k3_komanda", "    reg.need_registered()\n    p = D.load_panel(scope) if panel is None else panel", "    p = D.load_panel(scope) if panel is None else panel", "noreg")
    assert killed(check_before_register, m)
    m2 = load_mutant(f"{PKG}.k3_komanda", '        raise SystemExit("full до записи таблицы dev (DEV.csv / DEV.sha256 нет)")', "        return {}", "nodev")
    reg.register_all()
    assert killed(check_full_before_dev, m2)


@pytest.fixture
def pipeline(env):
    R.cmd_register()
    R.cmd_scan()
    R.cmd_dev()
    R.cmd_full()
    R.cmd_out()
    return env


def indep_m17(path, window: str) -> float:
    d = pd.read_parquet(path)
    d["date"] = pd.to_datetime(d["date"])
    ys = S.DEV_YEARS if window == "dev" else S.FULL_YEARS
    d = d[d["date"].dt.year.isin(ys) & (d["rv"] > 0)]
    if window == "dev":
        d = d[pd.to_datetime(d["tp"]) <= pd.Timestamp("2021-12-31")]
    r = d["rv"] / d["f"]
    return float((r - np.log(r) - 1).groupby(d["ticker"]).mean().mean())


def test_pipeline_outputs_equal_recomputation(pipeline):
    st = pd.read_csv(S.DOCS / "STUPENI.csv", comment="#")
    assert list(st["ступень"]) == [s.n for s in S.STEPS]
    for s in S.STEPS:
        for h in S.HORIZONS:
            r = st[st["ступень"] == s.n].iloc[0]
            assert abs(r[f"h{h}_М17_dev"] - indep_m17(S.series_path(s, h, "dev"), "dev")) < 5e-7
            if s.cand:
                assert abs(r[f"h{h}_М17_full"] - indep_m17(S.series_path(s, h, "full"), "full")) < 5e-7
                assert not S.series_path(S.BY_N["K0"], h, "full").exists()
    dev = pd.read_csv(S.DOCS / "DEV.csv", comment="#")
    assert dev["excl_pairs"].min() >= 23 and set(dev[dev["id"] == "K3.S1"]["excl_pairs"]) == {24} and set(dev[dev["id"] == "K3.S2"]["excl_pairs"]) == {23}
    assert (dev["excl_in_eval"] == 0).all()
    full = pd.read_csv(S.DOCS / "FULL.csv", comment="#")
    assert full["m17_full"].notna().sum() == 39 and (S.DOCS / "DEV.sha256").stat().st_mtime <= min(p.stat().st_mtime for p in S.OUT.glob("*.full.parquet"))


def test_pipeline_registry_and_first_line(pipeline):
    rs = reg.rows()
    assert sum(r["kind"] == "reg" for r in rs) == 42 and sum(r["kind"] == "res" for r in rs) == 42
    assert min(r["time"] for r in rs if r["kind"] == "res") >= max(r["time"] for r in rs if r["kind"] == "reg")
    head = (S.DOCS / "REZULTAT.md").read_text(encoding="utf-8").splitlines()[0]
    assert "коридоре" in head or "Единой ступени" in head
    assert "Просмотров full в этом круге: 39" in (S.DOCS / "REZULTAT.md").read_text(encoding="utf-8")


def test_check_does_not_write_and_detects_edit(pipeline):
    assert reg.check() == [] and O.check() == []
    before = snapshot(pipeline)
    assert R.main(["--check"]) == 0
    assert snapshot(pipeline) == before
    p = S.DOCS / "STUPENI.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("S1,", "S1x,", 1), encoding="utf-8")
    assert any("STUPENI.csv" in b for b in O.check())


def test_unknown_flag_refused_without_write(env):
    before = snapshot(env)
    assert R.main(["--freeze"]) == 2 and R.main([]) == 2
    assert snapshot(env) == before
