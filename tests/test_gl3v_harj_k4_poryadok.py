"""HARJ-K4, порядок и выходы: регистрация 42 пар до счёта (реестр во временном файле, боевой не трогается), DEV.csv записан раньше первого full, отказ без записи, контроль воспроизведения готовых клеток круга 3
на их рядах, числа выходов равны пересчёту из рядов, `--check` ничего не пишет. «Круг 3» в тесте — свой синтетический мир во временном каталоге (те же команды круга 3); сети и реальных данных нет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_komanda as R3, k3_kontrol as KC3, k3_spec as S3
from models_v2.gl3v.harj_k4 import k4_komanda as R, k4_kontrol as KC, k4_pary as PA, k4_reg as reg, k4_spec as S, k4_vyhody as O
from tests.test_gl3v_harj_k3_kit import killed, load_mutant, prep, raw_panel

RAW = raw_panel(seed=7, defect=("IRAO", "2015-01-20"))
KOM = "models_v2.gl3v.harj_k4.k4_komanda"


def setup_env(monkeypatch, tmp_path):
    monkeypatch.setattr(S3, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S3, "OUT", tmp_path / "out3")
    monkeypatch.setattr(S3, "DOCS", tmp_path / "docs3")
    monkeypatch.setattr(S3, "inputs_sha", lambda: "i" * 64)
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "out4")
    monkeypatch.setattr(S, "DOCS", tmp_path / "docs4")
    monkeypatch.setattr(S, "DEFEKT", tmp_path / "defekt")
    monkeypatch.setattr(D, "load_panel", lambda scope, fill=None: prep(RAW, scope))
    monkeypatch.setattr(KC3, "run", lambda h, w: {"x": {"ok": True, "max_rel_f": 0.0}})
    (tmp_path / "defekt").mkdir()
    return tmp_path


@pytest.fixture
def env(tmp_path, monkeypatch):
    return setup_env(monkeypatch, tmp_path)


def world3():
    """Круг 3 во временном каталоге: те же команды, что у настоящего круга 3 (регистрация → скан → dev → full → выходы)."""
    for cmd in (R3.cmd_register, R3.cmd_scan, R3.cmd_dev, R3.cmd_full, R3.cmd_out):
        cmd()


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
    must_exit(lambda: mod_run.compute(S.NEW[0], 1, "dev", prep(RAW, "dev")), "не зарегистрированы")
    assert not S.OUT.exists() or not list(S.OUT.glob("*.parquet"))


def check_full_before_dev(mod_run) -> None:
    must_exit(mod_run.cmd_full, "до записи таблицы dev")


def test_no_calculation_before_registration(env):
    check_before_register(R)
    assert not reg.rows()
    for cmd in (R.cmd_dev, R.cmd_scan, R.cmd_full, R.cmd_pary):
        with pytest.raises(SystemExit):
            cmd()
    assert not any(p.suffix == ".parquet" for p in env.rglob("*"))


def test_register_42_pairs_once(env):
    ids = R.cmd_register()
    assert len(ids) == 42 and len(reg.rows()) == 42 and len({(r["id"], r["h"]) for r in reg.rows()}) == 42
    assert {r["scope"] for r in reg.rows()} == {"dev"} and all(r["cycle"] == "K4" and r["team"] == "HARJ" and r["id"].startswith("K4.") for r in reg.rows())
    before = snapshot(env)
    with pytest.raises(SystemExit):
        R.cmd_register()
    assert snapshot(env) == before  # отказ — без записи


def test_full_needs_written_dev_table(env):
    R.cmd_register()
    check_full_before_dev(R)
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "DEV.csv").write_text("id,h\n", encoding="utf-8")
    must_exit(R.cmd_full, "до записи таблицы dev")  # sha256 не записан
    (S.DOCS / "DEV.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    must_exit(R.cmd_full, "изменён после записи")


def test_order_mutants(env):
    m = load_mutant(KOM, "    reg.need_registered()\n    p = D.load_panel(scope) if panel is None else panel", "    p = D.load_panel(scope) if panel is None else panel", "noreg4")
    assert killed(check_before_register, m)
    m2 = load_mutant(KOM, '        raise SystemExit("full до записи таблицы dev (DEV.csv / DEV.sha256 нет)")', "        return {}", "nodev4")
    reg.register_all()
    assert killed(check_full_before_dev, m2)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Весь порядок один раз на модуль (каталоги и реестр временные); тесты, правящие файлы, возвращают их как были."""
    mp = pytest.MonkeyPatch()
    root = setup_env(mp, tmp_path_factory.mktemp("k4"))
    world3()
    for cmd in (R.cmd_register, R.cmd_pary, R.cmd_scan, R.cmd_dev, R.cmd_full, R.cmd_out):
        cmd()
    yield root
    mp.undo()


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
    st = pd.read_csv(S.DOCS / "STUPENI.csv", comment="#").set_index("id")
    assert list(st.index) == list(O.ORDER) and len(st) == 16 + 11
    for s in S.GRID:  # 16 клеток: числа таблицы = пересчёт из рядов
        for h in S.HORIZONS:
            assert abs(st.loc[s.id, f"h{h}_М17_dev"] - indep_m17(S.series_path(s, h, "dev"), "dev")) < 5e-7
            assert abs(st.loc[s.id, f"h{h}_М17_full"] - indep_m17(S.series_path(s, h, "full"), "full")) < 5e-7
    assert st.loc[[s.id for s in S.K3_OTHER], "источник"].eq("круг 3").all() and (st["источник"] == "круг 4").sum() == 14
    dev = pd.read_csv(S.DOCS / "DEV.csv", comment="#")
    assert (dev["excl_in_eval"] == 0).all() and set(dev[dev["id"] == "K4.k5-W2"]["excl_pairs"]) == {24} and set(dev[dev["id"] == "K4.k1-W2"]["excl_pairs"]) == {23}
    full = pd.read_csv(S.DOCS / "FULL.csv", comment="#")
    assert full[full["источник"] == "круг 4"]["m17_full"].notna().sum() == 42
    assert (S.DOCS / "DEV.sha256").stat().st_mtime <= min(p.stat().st_mtime for p in S.OUT.glob("*.full.parquet"))


def test_pipeline_registry_text_and_control(pipeline):
    rs = [r for r in reg.rows() if r["id"].startswith("K4.")]
    assert sum(r["kind"] == "reg" for r in rs) == 42 and sum(r["kind"] == "res" for r in rs) == 42
    assert min(r["time"] for r in rs if r["kind"] == "res") >= max(r["time"] for r in rs if r["kind"] == "reg")
    text = (S.DOCS / "REZULTAT.md").read_text(encoding="utf-8")
    assert "коридор" in text.splitlines()[0] and "Номер попытки: 4" in text and "Просмотров full в этом круге: 42" in text and "69 + 42 = 111" in text
    assert "все ok: True" in text and (S.DOCS / "KONTROL_FULL.json").exists()


def test_control_reproduces_k3_series_and_fails_on_change(pipeline):
    for w in ("dev", "full"):
        res = KC.run(w)
        assert len(res) == 3 and all(v["ok"] and v["max_rel_f"] <= 1e-9 for c in res.values() for v in c.values())
    p = S3.series_path(S3.BY_N["S3k"], 5, "dev")
    d = pd.read_parquet(p)
    d.loc[d.index[7], "f"] *= 1.001  # одна правка готового ряда
    raw = p.read_bytes()
    d.to_parquet(p, index=False)
    try:
        assert not KC.run("dev")["h5.dev"]["K3.S3k"]["ok"]
    finally:
        p.write_bytes(raw)


def test_tickers_not_pooled(pipeline):
    tk = pd.read_csv(S.DOCS / "TIKERY.csv", comment="#")
    full = pd.read_csv(S.DOCS / "STUPENI.csv", comment="#").set_index("id")
    for (sid, h), g in tk.groupby(["id", "h"]):
        assert len(g) == 17 and g["QLIKE_full"].nunique() > 10 and abs(g["QLIKE_full"].mean() - full.loc[sid, f"h{h}_М17_full"]) < 5e-6, "17 бумаг со своими QLIKE, среднее = М17"


def check_tikery(mod) -> None:
    sel = O.V.select(*(lambda t16: (t16, O.table_all(t16)))(O.table_grid(O.read_table("DEV.csv"), O.read_table("FULL.csv"))))
    ch = mod.selected_ids(sel) if hasattr(mod, "selected_ids") else O.selected_ids(sel)
    tk = mod.tikery(ch, O.loaded(list(ch)))
    assert all(g["QLIKE_full"].nunique() > 10 for _, g in tk.groupby(["id", "h"])), "оценки тикеров совпали (пул)"


def test_tickers_pooled_mutant_killed(pipeline):
    check_tikery(O)
    m = load_mutant("models_v2.gl3v.harj_k4.k4_vyhody", '"QLIKE_full": f6(q["full"][tk])', '"QLIKE_full": f6(q["full"].mean())', "pool4")
    assert killed(check_tikery, m)


def test_koef_has_slopes_sum_and_negative_share(pipeline):
    kf = pd.read_csv(S.DOCS / "KOEF.csv", comment="#")
    rows = kf[kf["якорь"].notna()]
    assert np.allclose(rows["сумма_наклонов"], rows["b_d"] + rows["b_w"] + rows["b_m"], atol=3e-6)
    assert rows["доля_отриц_наклонов"].between(0, 1).all() and kf["бумага"].str.startswith("ИТОГО").sum() == 3


def test_pary_5skachkov_24_per_horizon(pipeline):
    d = pd.read_csv(S.DEFEKT / PA.NAME)
    assert list(d.columns) == PA.COLS and d.groupby("горизонт").size().to_dict() == {1: 24, 5: 24, 22: 24}
    assert (d.groupby("горизонт")["k"].apply(lambda s: (s == 22).sum()) == 1).all(), "ровно одна пара лага скачка 22 на горизонт"


def test_check_does_not_write_and_detects_edit(pipeline):
    assert reg.check() == [] and O.check() == []
    before = snapshot(pipeline)
    assert R.main(["--check"]) == 0
    assert snapshot(pipeline) == before
    p = S.DOCS / "STUPENI.csv"
    orig = p.read_text(encoding="utf-8")
    p.write_text(orig.replace("k5-W2,", "k5-W2x,", 1), encoding="utf-8")
    try:
        assert any("STUPENI.csv" in b for b in O.check())
    finally:
        p.write_text(orig, encoding="utf-8")


def test_unknown_flag_refused_without_write(env):
    before = snapshot(env)
    assert R.main(["--freeze"]) == 2 and R.main([]) == 2
    assert snapshot(env) == before
